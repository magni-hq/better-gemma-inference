"""Image patch ``step_timing``: per-step GPU busy / GPU idle / host time of real serving (measurement only).

Target: ``vllm/v1/worker/gpu/model_runner.py`` of the pinned image (vLLM v0.33.0, Model Runner V2, 2519 lines).

Why: at 1K x 64 the client's inter-chunk time of decode-only steps is 46-49 ms while the torch profile's GPU kernel
time of those steps is ~38 ms (D-132); at 1K x 16 it is ~32.6 ms. The profiler inflates host time, so the gap has
to be measured unprofiled. With the single-process executor the worker runs in the engine-core process, so two
CUDA events per step (recorded on the main stream when ``execute_model`` starts and when ``sample_tokens`` has
launched the drafter) give, per step, the GPU span (start -> end event) and the GPU idle before the step (previous
end event -> this start event: zero when the GPU was still busy). CPU stamps at the same points give the in-runner
host time and the engine-side host time between steps (update_from_output, output queue, schedule).

A third event ("mid", just before the drafter reads the target's hidden states) splits the span into target + verify
and draft (``draft_ms``). Statistics are aggregated per class (decode-only / mixed, by running-request bucket) and logged as one INFO line
``g4bench step_timing: {json}`` every ``G4_STEP_TIMING_EVERY`` (default 500) steps. Events are read only once they
have completed (``query()``), so the patch never synchronises. Env ``G4_STEP_TIMING`` unset: the hook checks a
cached None and returns; the runner behaves exactly as upstream.
"""

from __future__ import annotations

NAME = "step_timing"
MODULE = "vllm"
RELPATH = "v1/worker/gpu/model_runner.py"
MARKER = "# g4bench:step_timing"
ENV = "G4_STEP_TIMING"

HELPER_ANCHOR = """\


class GPUModelRunner(LoRAModelRunnerMixin):
"""
HELPER_TEMPLATE = '''\


{marker} (g4inference-optimization-lab image patch, measurement only): per-step GPU busy / idle / host
# timing when {env} is set. Unset: upstream.
_G4_ST = []


def _g4_st_hook(event, runner, arg=None):
    if not _G4_ST:
        import os

        _G4_ST.append(_G4StepTiming() if os.environ.get("{env}", "").strip() else None)
    st = _G4_ST[0]
    if st is not None:
        st.on(event, runner, arg)


class _G4StepTiming:
    BUCKETS = ((1, 1), (2, 4), (5, 15), (16, 16), (17, 32), (33, 63), (64, 4096))

    def __init__(self):
        import collections
        import logging
        import os
        import time

        self.time = time
        self.log = logging.getLogger("vllm.g4bench.step_timing")
        self.every = int(os.environ.get("G4_STEP_TIMING_EVERY", "500") or 500)
        self.cur = None  # [start_event, t_cpu_start, key]
        self.prev_end = None  # (end_event, t_cpu_end) of the previous step
        self.pending = []  # [prev_end_event, start_event, end_event, key, host_between_ms, runner_cpu_ms]
        self.agg = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0])
        self.n = 0

    def _key(self, so):
        nst = so.num_scheduled_tokens
        nreq = len(nst)
        mixed = bool(so.scheduled_new_reqs) or (nreq > 0 and max(nst.values()) > 72)
        b = next(f"{{lo}}-{{hi}}" for lo, hi in self.BUCKETS if lo <= nreq <= hi) if nreq else "0"
        return f"{{'mixed' if mixed else 'decode'}}:{{b}}"

    def on(self, event, runner, arg):
        import torch

        if event == "start":
            so = arg
            if so is None or so.total_num_scheduled_tokens == 0:
                self.cur = None
                return
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self.cur = [ev, self.time.perf_counter(), self._key(so), so.total_num_scheduled_tokens, None]
        elif event == "mid" and self.cur is not None:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self.cur[4] = ev
        elif event == "end" and self.cur is not None:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            t = self.time.perf_counter()
            s_ev, t0, key, ntok, mid = self.cur
            self.cur = None
            host_between = (t0 - self.prev_end[1]) * 1e3 if self.prev_end is not None else -1.0
            self.pending.append([self.prev_end[0] if self.prev_end else None, s_ev, ev, key, host_between,
                                 (t - t0) * 1e3, ntok, mid])
            self.prev_end = (ev, t)
            self._drain()

    def _drain(self):
        keep = []
        for p in self.pending:
            pe, se, ee, key, hb, rc, ntok, mid = p
            if not ee.query():
                keep.append(p)
                continue
            a = self.agg[key]
            a[0] += 1
            a[1] += se.elapsed_time(ee)  # GPU span of the step (start event -> drafter launched)
            if pe is not None and hb >= 0 and hb < 1000.0:  # skip idle periods between requests
                a[2] += pe.elapsed_time(se)  # GPU idle before the step
                a[3] += hb
                a[6] += 1
            a[4] += rc
            a[5] += ntok
            if mid is not None:
                a[7] += mid.elapsed_time(ee)  # GPU span of the drafter
                a[8] += 1
            self.n += 1
            if self.n % self.every == 0:
                self.dump()
        self.pending = keep

    def dump(self):
        import json

        out = {{}}
        for k, (c, span, idle, hb, rc, ntok, c2, dr, cd) in sorted(self.agg.items()):
            out[k] = {{"n": c, "gpu_span_ms": round(span / c, 3), "gpu_idle_before_ms": round(idle / max(c2, 1), 3),
                      "host_between_ms": round(hb / max(c2, 1), 3), "runner_cpu_ms": round(rc / c, 3),
                      "tokens": round(ntok / c, 1), "draft_ms": round(dr / max(cd, 1), 3)}}
        self.log.info("g4bench step_timing: %s", json.dumps({{"steps": self.n, "classes": out}}))
'''

START_ANCHOR = """\
        if not dummy_run:
            # Update the request states.
            self.update_pp_decode_requests()
"""
START_NEW = f"""\
        if not dummy_run:
            _g4_st_hook("start", self, scheduler_output)  {MARKER}
            # Update the request states.
            self.update_pp_decode_requests()
"""

MID_ANCHOR = """\
            spec_hidden_states = get_drafter_hidden_states(
                self.model, draft_hidden_states
            )
"""
MID_NEW = f"""\
            _g4_st_hook("mid", self)  {MARKER}
            spec_hidden_states = get_drafter_hidden_states(
                self.model, draft_hidden_states
            )
"""

END_ANCHOR = """\
        model_runner_output.ec_connector_output = ec_connector_output

        return async_output

    def take_draft_token_ids(self) -> DraftTokenIds | None:
"""
END_NEW = f"""\
        model_runner_output.ec_connector_output = ec_connector_output

        _g4_st_hook("end", self)  {MARKER}
        return async_output

    def take_draft_token_ids(self) -> DraftTokenIds | None:
"""


class PatchError(RuntimeError):
    pass


def edits() -> tuple[tuple[str, str], ...]:
    helper = HELPER_TEMPLATE.format(marker=MARKER, env=ENV)
    return ((HELPER_ANCHOR, helper + HELPER_ANCHOR), (START_ANCHOR, START_NEW), (MID_ANCHOR, MID_NEW),
            (END_ANCHOR, END_NEW))


def patch_text(src: str) -> tuple[str, bool]:
    """Return (patched source, changed). Idempotent; raises PatchError unless each anchor occurs exactly once."""
    eds = edits()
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
