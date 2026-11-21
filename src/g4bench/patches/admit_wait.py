"""Image patch ``admit_wait``: hold the next engine step a few ms after a completion to admit its replacement.

CLOSED-LOOP-DEPENDENT (D-126). With synchronous scheduling (our leads run ``--no-async-scheduling``) vLLM v0.33.0's
``EngineCore.step`` schedules step N+1 the moment step N's outputs are queued. A closed-loop client (InferenceX keeps
c requests in flight) sends the replacement only after it has received the finished request's last token, i.e. while
step N+1 is already running, so the replacement waits a whole decode step before its prefill is even scheduled
(1K x 4: steady-state TTFT 106-114 ms vs 73 ms at c = 1, tight because arrivals are phase-locked to steps). Waiting
G ms on the input queue before scheduling N+1, only after a step that finished requests, lets the replacement join
N+1: TTFT drops by about one decode step minus G, at a cost of up to G ms of GPU idle per completion (~1 per 1024
output tokens per request). Outputs are unchanged (scheduling order only). The gain exists when arrivals follow
completions (closed-loop benchmarks, agent loops); with independent arrivals it only costs the idle time. Report
results with it as closed-loop-dependent.

Target: ``vllm/v1/engine/core.py`` of the pinned image (vLLM v0.33.0, github.com/vllm-project/vllm tag v0.33.0, 2860
lines). The patched file loads this file by absolute path (``/opt/g4patches/admit_wait.py`` in the image) only when
``G4_ADMIT_WAIT_MS`` > 0; unset, the hook resolves to None on its first call and ``step()`` runs upstream code.

Edits (2 anchors, each exactly once upstream; the batch-queue/async path is untouched):
  1. helper ``_g4_aw()`` before ``_R = TypeVar("_R")`` (line 118).
  2. ``EngineCore.step`` (667-697): ``_g4_aw().before(self)`` after the ``has_requests()`` early return and before
     ``schedule()``; ``_g4_aw().note(engine_core_outputs)`` before the return.

Why there: ``run_busy_loop`` (1621) -> ``_process_engine_step`` (1678) puts the step's outputs on ``output_queue``
right after ``step_fn`` returns, and ``post_step`` updates the draft tokens, both before the next ``step()`` call; so
at the hook the client already has its tokens in flight and the scheduler state is complete. Requests reach
``input_queue`` (1184) pre-processed by the input thread and are handled exactly as ``_process_input_queue`` does
(``_handle_client_request(*req)``). ``EngineCore`` without a queue (in-process) is left alone.

Policy: wait only if the previous step finished n >= 1 requests, nothing is waiting, and at most
``G4_ADMIT_WAIT_MAX_RUNNING`` (default 16) requests are still running; stop as soon as n new requests are waiting or
after ``G4_ADMIT_WAIT_MS``. Counters (``g4bench admit_wait: {json}``) on the first step after a >= 2 s gap and every
``G4_ADMIT_WAIT_LOG_EVERY`` (default 20) waits and at exit: waits, admitted, timeouts, wait_ms_sum, arrive_ms_sum (time to the
first arrival, admitted waits only), arrive_ms_max, and a histogram of first-arrival times.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import queue
import time

NAME = "admit_wait"
MODULE = "vllm"
RELPATH = "v1/engine/core.py"  # relative to the vllm package directory
MARKER = "# g4bench:admit_wait"
ENV = "G4_ADMIT_WAIT_MS"
ENV_MAX_RUNNING = "G4_ADMIT_WAIT_MAX_RUNNING"
ENV_LOG_EVERY = "G4_ADMIT_WAIT_LOG_EVERY"
ENVS = (ENV, ENV_MAX_RUNNING, ENV_LOG_EVERY)
IDLE_FLUSH_S = 2.0
HIST_EDGES_MS = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0, float("inf"))
LOG_PREFIX = "g4bench admit_wait: "
RUNTIME_PATH = str(pathlib.Path(__file__).resolve())

HELPER_ANCHOR = '_R = TypeVar("_R")  # Return type for collective_rpc\n'
HELPER_TEMPLATE = '''\
_R = TypeVar("_R")  # Return type for collective_rpc

{marker} (g4inference-optimization-lab image patch): when {env} > 0 the sync step waits up to that many ms after
# a step that finished requests, so their closed-loop replacements join the next step (D-126). Unset: upstream.
_G4_AW_RUNTIME = {runtime!r}
_G4_AW = []


class _G4AwOff:
    def before(self, core):
        pass

    def note(self, outputs):
        pass


def _g4_aw():
    if not _G4_AW:
        import os

        obj = _G4AwOff()
        try:
            on = float(os.environ.get("{env}", "") or 0) > 0
        except ValueError:
            on = False
        if on:
            import importlib.util
            import sys

            name = "g4patch_runtime_{name}"
            mod = sys.modules.get(name)
            if mod is None:
                spec = importlib.util.spec_from_file_location(name, _G4_AW_RUNTIME)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[name] = mod
                spec.loader.exec_module(mod)
            obj = mod.AdmitWait()
        _G4_AW.append(obj)
    return _G4_AW[0]
'''

STEP_ANCHOR = """\
        if not self.scheduler.has_requests():
            return {}, False
        scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
        future = self.model_executor.execute_model(scheduler_output, non_block=True)
"""
STEP_NEW = f"""\
        if not self.scheduler.has_requests():
            return {{}}, False
        _g4_aw().before(self)  {MARKER}
        scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
        future = self.model_executor.execute_model(scheduler_output, non_block=True)
"""

RET_ANCHOR = """\
        self._attach_weight_version(engine_core_outputs)

        return engine_core_outputs, scheduler_output.total_num_scheduled_tokens > 0
"""
RET_NEW = f"""\
        self._attach_weight_version(engine_core_outputs)
        _g4_aw().note(engine_core_outputs)  {MARKER}

        return engine_core_outputs, scheduler_output.total_num_scheduled_tokens > 0
"""


def edits(runtime_path: str = RUNTIME_PATH) -> tuple[tuple[str, str], ...]:
    helper = HELPER_TEMPLATE.format(marker=MARKER, env=ENV, runtime=runtime_path, name=NAME)
    return ((HELPER_ANCHOR, helper), (STEP_ANCHOR, STEP_NEW), (RET_ANCHOR, RET_NEW))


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


def count_finished(outputs) -> int:
    n = 0
    for eco in (outputs or {}).values():
        for o in getattr(eco, "outputs", None) or ():
            if getattr(o, "finish_reason", None) is not None:
                n += 1
    return n


class AdmitWait:
    def __init__(self, environ=None, clock=time.monotonic):
        self.wait_s = max(_env_num(ENV, 0.0, environ), 0.0) / 1000.0
        self.max_running = int(_env_num(ENV_MAX_RUNNING, 16, environ))
        self.log_every = max(int(_env_num(ENV_LOG_EVERY, 20, environ)), 0)
        self.clock = clock
        self.pending = 0
        self.last_t = None
        self.dirty = False
        self.c = dict(waits=0, admitted=0, timeouts=0, wait_ms_sum=0.0, arrive_ms_sum=0.0, arrive_ms_max=0.0)
        self.hist = [0] * len(HIST_EDGES_MS)  # first-arrival time, admitted waits: <= 2, 4, 8, 16, 32, 64, inf ms
        if environ is None:
            import atexit

            atexit.register(self.log)

    def note(self, outputs) -> None:
        self.pending = count_finished(outputs)

    def before(self, core) -> None:
        now = self.clock()
        if self.dirty and self.last_t is not None and now - self.last_t >= IDLE_FLUSH_S:
            self.log()
        self.last_t = now
        n, self.pending = self.pending, 0
        q = getattr(core, "input_queue", None)
        if n <= 0 or self.wait_s <= 0 or q is None:
            return
        s = core.scheduler
        if len(s.waiting) > 0 or len(s.running) > self.max_running:
            return
        c = self.c
        c["waits"] += 1
        self.dirty = True
        t0 = now
        deadline = t0 + self.wait_s
        first = None
        while True:
            rem = deadline - self.clock()
            if rem <= 0:
                break
            try:
                req = q.get(timeout=rem)
            except queue.Empty:
                break
            core._handle_client_request(*req)
            if first is None and len(s.waiting) > 0:
                first = self.clock()
            if len(s.waiting) >= n:
                break
        while not q.empty():
            core._handle_client_request(*q.get_nowait())
        t1 = self.clock()
        c["wait_ms_sum"] += (t1 - t0) * 1e3
        if len(s.waiting) >= n:
            c["admitted"] += 1
            a = ((first or t1) - t0) * 1e3
            c["arrive_ms_sum"] += a
            c["arrive_ms_max"] = max(c["arrive_ms_max"], a)
            self.hist[next(i for i, e in enumerate(HIST_EDGES_MS) if a <= e)] += 1
        else:
            c["timeouts"] += 1
        if self.log_every and c["waits"] % self.log_every == 0:
            self.log()

    def line(self) -> str:
        d = {k: round(v, 2) for k, v in self.c.items()}
        d["arrive_hist_ms_2_4_8_16_32_64_inf"] = list(self.hist)
        return LOG_PREFIX + json.dumps(d, sort_keys=True)

    def log(self) -> None:
        self.dirty = False
        logger.warning(self.line())
