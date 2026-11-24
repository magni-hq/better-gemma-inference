"""Image patch ``late_sched``: build the next batch just before the GPU runs dry instead of as early as possible.

Why: with synchronous scheduling and an MTP drafter, vLLM v0.33.0 returns a step's tokens as soon as the target's
sampled ids are on the host and schedules step N+1 right away, although the GPU still has the draft passes of step N
queued (several ms). Nothing is gained by freezing the batch that early: the new step cannot start before the drafter
ends, and every request that arrives in between waits one more full step. Late binding keeps draining the input
queue while the GPU is still busy and schedules just in time.

Policy (no knowledge of completions, request counts or the client): after a step, if the previous step's last GPU
work is still running, process arrivals for up to ``h`` ms, then schedule. ``h`` adapts per running-request bucket:
+``STEP_UP_MS`` after a step whose forward launch found the GPU still busy, -(idle + ``BACKOFF_MS``) after one that let
the GPU idle more than ``IDLE_TOL_MS``, capped by ``G4_LATE_SCHED_MAX_MS``. The GPU idle is measured between an event
recorded behind the drafter and one recorded at the target's forward launch (vLLM's own ``step_timing.forward_start``
hook), i.e. after input preparation; only decode-only steps adjust ``h`` (a step that admits a prompt has longer host
preparation), and every hold ends as soon as the GPU is seen idle. ``G4_LATE_SCHED_MAX_MS=0`` measures without holding.
Outputs are unchanged (scheduling order only).

Contrast with ``admit_wait`` (D-126, rejected): that one waits only after completions, for exactly as many arrivals,
and lets the GPU idle. Late binding shortens the admission wait under any arrival process by up to ``h``; in a
closed-loop benchmark a replacement request gains a whole step when it happens to arrive inside the window.

Target: ``vllm/v1/engine/core.py`` (2860 lines), class EngineCore and ``_process_engine_step`` (1683). The anchors are
disjoint from admit_wait's. Loaded by absolute path at run time only when ``G4_LATE_SCHED_MAX_MS`` is set.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import queue
import time
from collections import deque

NAME = "late_sched"
MODULE = "vllm"
RELPATH = "v1/engine/core.py"  # relative to the vllm package directory
MARKER = "# g4bench:late_sched"
ENV = "G4_LATE_SCHED_MAX_MS"
ENV_MIN_RUNNING = "G4_LATE_SCHED_MIN_RUNNING"
ENV_LOG_EVERY = "G4_LATE_SCHED_LOG_EVERY"
ENV_POLL_US = "G4_LATE_SCHED_POLL_US"
ENV_BACKOFF_MS = "G4_LATE_SCHED_BACKOFF_MS"
ENVS = (ENV, ENV_MIN_RUNNING, ENV_LOG_EVERY, ENV_POLL_US, ENV_BACKOFF_MS)
STEP_UP_MS = 0.1
BACKOFF_MS = 0.5
IDLE_TOL_MS = 0.15
POLL_S = 0.0005
LOG_PREFIX = "g4bench late_sched: "
RUNTIME_PATH = str(pathlib.Path(__file__).resolve())

HELPER_ANCHOR = "\n\nclass EngineCore:\n"
HELPER_TEMPLATE = '''

{marker} (g4inference-optimization-lab image patch): when {env} is set, hold scheduling while the GPU is busy
# with the previous step's drafter, so late arrivals join the next batch. Unset: upstream.
_G4_LS_RUNTIME = {runtime!r}
_G4_LS = []


def _g4_ls():
    if not _G4_LS:
        import os

        obj = None
        if os.environ.get("{env}", "").strip():
            import importlib.util

            spec = importlib.util.spec_from_file_location("g4patch_runtime_{name}", _G4_LS_RUNTIME)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            obj = mod.LateSched()
        _G4_LS.append(obj)
    return _G4_LS[0]


class EngineCore:
'''

STEP_ANCHOR = "        outputs, model_executed = self.step_fn()\n"
STEP_NEW = f"""\
        _g4_lso = _g4_ls()  {MARKER}
        if _g4_lso is not None:
            _g4_lso.before(self)
        outputs, model_executed = self.step_fn()
        if _g4_lso is not None:
            _g4_lso.after(model_executed)
"""


def edits(runtime_path: str = RUNTIME_PATH) -> tuple[tuple[str, str], ...]:
    helper = HELPER_TEMPLATE.format(marker=MARKER, env=ENV, runtime=runtime_path, name=NAME)
    return ((HELPER_ANCHOR, helper), (STEP_ANCHOR, STEP_NEW))


class PatchError(RuntimeError):
    pass


def patch_text(src: str, runtime_path: str = RUNTIME_PATH) -> tuple[str, bool]:
    """Return (patched source, changed). Idempotent; raises PatchError on any anchor mismatch."""
    eds = edits(runtime_path)
    if MARKER in src:
        for _, new in eds:
            if src.count(new) != 1:
                raise PatchError(f"{NAME}: file carries the marker but a patched block is missing or duplicated")
        return src, False
    out = src
    for anchor, new in eds:
        n = out.count(anchor)
        if n != 1:
            raise PatchError(f"{NAME}: anchor found {n} times (expected exactly 1):\n{anchor}")
        out = out.replace(anchor, new, 1)
    return out, True


# --------------------------------------------------------------------------------------------------- runtime
logger = logging.getLogger("vllm.g4patch." + NAME)


def _env_num(name: str, default: float, environ=None) -> float:
    raw = (os.environ if environ is None else environ).get(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def bucket(n: int) -> int:
    """Upper edge of the running-request bucket (one controller per bucket)."""
    for edge in (1, 2, 4, 8, 16, 32, 64):
        if n <= edge:
            return edge
    return 4096


def _cuda_event():
    import torch

    ev = torch.cuda.Event(enable_timing=True)
    ev.record()  # on the current (main) stream of the engine thread
    return ev


def _find_runner(core):
    w = core.model_executor.driver_worker
    for _ in range(4):
        r = getattr(w, "model_runner", None)
        if r is not None:
            return r
        w = getattr(w, "worker", None)
    raise AttributeError("model_runner not found")


class LateSched:
    def __init__(self, environ=None, clock=time.monotonic, new_event=_cuda_event):
        self.max_ms = max(_env_num(ENV, 0.0, environ), 0.0)
        self.min_running = int(_env_num(ENV_MIN_RUNNING, 2, environ))
        self.log_every = max(int(_env_num(ENV_LOG_EVERY, 500, environ)), 0)
        self.poll_s = max(_env_num(ENV_POLL_US, POLL_S * 1e6, environ), 1.0) / 1e6
        self.backoff_ms = max(_env_num(ENV_BACKOFF_MS, BACKOFF_MS, environ), 0.0)
        self.clock, self.new_event = clock, new_event
        self.runner = None
        self.off = False
        self.h: dict[int, float] = {}
        self.prev_end = None  # event behind the last executed step's drafter
        self.prev_key = 0  # running-request bucket after that step
        self.fwd = None  # event recorded at this step's forward launch
        self.mixed = False
        self.pending: deque = deque()  # (prev_end, fwd, key, mixed)
        self.stat: dict[str, list[float]] = {}  # key -> [steps, idle ms, late steps, hold ms, arrivals in holds]
        self.n = 0
        if environ is None:
            import atexit

            atexit.register(self.log)

    def _attach(self, core) -> None:
        try:
            self.runner = _find_runner(core)
            timing = self.runner.step_timing
            orig = timing.forward_start

            def forward_start(*a, **k):
                if self.fwd is None and self.prev_end is not None:
                    self.fwd = self.new_event()
                return orig(*a, **k)

            timing.forward_start = forward_start
        except Exception as e:  # noqa: BLE001 - never break serving: run as upstream
            self.off = True
            logger.warning("%sdisabled (%s: %s)", LOG_PREFIX, type(e).__name__, e)

    def _cell(self, key: int, mixed: bool) -> list[float]:
        return self.stat.setdefault(f"{'mixed' if mixed else 'decode'}:{key}", [0, 0.0, 0, 0.0, 0])

    def _drain(self) -> None:
        while self.pending:
            pe, fw, key, mixed = self.pending[0]
            if not (pe.query() and fw.query()):
                return
            self.pending.popleft()
            idle = max(pe.elapsed_time(fw), 0.0)
            c = self._cell(key, mixed)
            c[0] += 1
            c[1] += idle
            c[2] += idle > IDLE_TOL_MS
            self.n += 1
            if not mixed:
                h = self.h.get(key, 0.0)
                h = h - idle - self.backoff_ms if idle > IDLE_TOL_MS else h + STEP_UP_MS
                self.h[key] = min(max(h, 0.0), self.max_ms)
            if self.log_every and self.n % self.log_every == 0:
                self.log()

    def before(self, core) -> None:
        if self.off:
            return
        if self.runner is None:
            self._attach(core)
            if self.off:
                return
        self._drain()
        s = core.scheduler
        key = bucket(len(s.running))
        self.prev_key, self.fwd = key, None
        n_wait = len(s.waiting)
        h = self.h.get(key, 0.0)
        if h > 0 and len(s.running) >= self.min_running and self.prev_end is not None:
            t0 = self.clock()
            deadline = t0 + h / 1e3
            q = core.input_queue
            while not self.prev_end.query():
                rem = deadline - self.clock()
                if rem <= 0:
                    break
                try:
                    req = q.get(timeout=min(rem, self.poll_s))
                except queue.Empty:
                    continue
                core._handle_client_request(*req)
            c = self._cell(key, False)
            c[3] += (self.clock() - t0) * 1e3
            c[4] += max(len(s.waiting) - n_wait, 0)
        self.mixed = len(s.waiting) > 0  # the step may admit a prompt: measure it separately

    def after(self, model_executed: bool) -> None:
        if self.off:
            return
        if not model_executed:
            self.prev_end = None
            return
        if self.prev_end is not None and self.fwd is not None:
            self.pending.append((self.prev_end, self.fwd, self.prev_key, self.mixed))
        self.prev_end = self.new_event()

    def line(self) -> str:
        d = {k: {"steps": int(c[0]), "idle_ms": round(c[1] / max(c[0], 1), 3), "late": int(c[2]),
                 "hold_ms": round(c[3] / max(c[0], 1), 2), "arrived": int(c[4])} for k, c in sorted(self.stat.items())}
        return LOG_PREFIX + json.dumps({"h_ms": {k: round(v, 2) for k, v in sorted(self.h.items())}, "classes": d})

    def log(self) -> None:
        logger.warning(self.line())
