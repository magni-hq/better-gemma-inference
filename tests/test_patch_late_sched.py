"""Image patch late_sched: anchors, idempotency, env gate, and the adaptive hold policy."""

import queue
import types

import pytest

from g4bench.patches import apply as A
from g4bench.patches import late_sched as P

# Synthetic excerpt of vLLM v0.33.0 vllm/v1/engine/core.py (anchored parts verbatim).
UPSTREAM = '''\
import queue


class EngineCore:
    def _process_engine_step(self):
        # Step the engine core.
        outputs, model_executed = self.step_fn()
        # Put EngineCoreOutputs into the output queue.
        return model_executed
'''


class Ev:
    """Fake CUDA event on a simulated GPU timeline (ms)."""

    def __init__(self, sim, t):
        self.sim, self.t = sim, t

    def query(self):
        return self.sim.now >= self.t

    def elapsed_time(self, other):
        return other.t - self.t


class Sim:
    def __init__(self):
        self.now = 0.0  # ms
        self.gpu_free = 0.0

    def clock(self):
        return self.now / 1e3

    def event(self):
        return Ev(self, max(self.now, self.gpu_free))


class FakeQueue:
    def __init__(self, sim, arrivals=()):
        self.sim, self.arrivals = sim, sorted(arrivals)

    def get(self, timeout):
        end = self.sim.now + timeout * 1e3
        if self.arrivals and self.arrivals[0] <= end:
            self.sim.now = max(self.sim.now, self.arrivals[0])
            return ("add", self.arrivals.pop(0))
        self.sim.now = end
        raise queue.Empty


def make(max_ms="8", running=4, arrivals=()):
    sim = Sim()
    ls = P.LateSched({P.ENV: max_ms, P.ENV_LOG_EVERY: "0"}, sim.clock, sim.event)
    timing = types.SimpleNamespace(forward_start=lambda: None)
    sched = types.SimpleNamespace(running=[0] * running, waiting=[])
    core = types.SimpleNamespace(
        scheduler=sched, input_queue=FakeQueue(sim, arrivals),
        _handle_client_request=lambda kind, r: sched.waiting.append(r),
        model_executor=types.SimpleNamespace(driver_worker=types.SimpleNamespace(
            worker=types.SimpleNamespace(model_runner=types.SimpleNamespace(step_timing=timing)))))
    return sim, ls, core, timing


def step(sim, ls, core, timing, host_ms=2.0, target_ms=15.0, draft_ms=7.0):
    """One engine step: late_sched.before, host prep, forward launch, wait for the target, drafter still queued."""
    ls.before(core)
    sim.now += host_ms
    timing.forward_start()
    start = max(sim.now, sim.gpu_free)
    sim.gpu_free = start + target_ms + draft_ms
    sim.now = start + target_ms
    ls.after(True)
    core.scheduler.waiting.clear()


def test_registered():
    assert "late_sched" in A.KNOWN


def test_patch_idempotent_and_compiles():
    out, changed = P.patch_text(UPSTREAM, "/opt/g4patches/late_sched.py")
    assert changed and out.count(P.MARKER) == 2
    compile(out, "core.py", "exec")
    assert P.patch_text(out, "/opt/g4patches/late_sched.py") == (out, False)


def test_anchor_missing_raises():
    with pytest.raises(P.PatchError):
        P.patch_text(UPSTREAM.replace("self.step_fn()", "self.step()"))


def test_env_unset_is_upstream(monkeypatch):
    monkeypatch.delenv(P.ENV, raising=False)
    ns = {}
    exec(compile(P.patch_text(UPSTREAM)[0], "core.py", "exec"), ns)
    core = ns["EngineCore"]()
    core.step_fn = lambda: ({}, True)
    assert ns["_g4_ls"]() is None and core._process_engine_step() is True


def test_hold_converges_below_draft_minus_host_time():
    sim, ls, core, timing = make()
    for _ in range(400):
        step(sim, ls, core, timing)
    # 7 ms of drafting minus 2 ms of host work: about 5 ms of free hold, with almost no GPU idle
    assert 4.0 <= ls.h[4] <= 5.3
    c = ls.stat["decode:4"]
    assert c[1] / c[0] < 0.05


def test_hold_stays_zero_when_gpu_is_never_ahead():
    sim, ls, core, timing = make()
    for _ in range(100):
        step(sim, ls, core, timing, host_ms=9.0)
    assert ls.h[4] == 0.0


def test_max_ms_zero_measures_only():
    sim, ls, core, timing = make(max_ms="0")
    for _ in range(50):
        step(sim, ls, core, timing)
    assert ls.h[4] == 0.0 and ls.stat["decode:4"][3] == 0.0 and ls.stat["decode:4"][0] > 40


def test_arrival_inside_the_window_is_admitted():
    sim, ls, core, timing = make()
    for _ in range(200):
        step(sim, ls, core, timing)
    core.input_queue.arrivals = [sim.now + 3.0]
    ls.before(core)
    assert len(core.scheduler.waiting) == 1 and ls.mixed


def test_hold_never_outlasts_the_gpu():
    sim, ls, core, timing = make()
    for _ in range(200):
        step(sim, ls, core, timing)
    sim.gpu_free = sim.now + 1.0  # much less GPU work queued than usual
    ls.prev_end = sim.event()
    t0 = sim.now
    ls.before(core)
    assert sim.now - t0 <= 1.0 + P.POLL_S * 1e3


def test_single_request_is_left_alone():
    sim, ls, core, timing = make(running=1)
    for _ in range(50):
        step(sim, ls, core, timing)
    assert ls.stat["decode:1"][3] == 0.0


def test_unknown_runner_layout_disables():
    sim, ls, core, _ = make()
    core.model_executor = types.SimpleNamespace(driver_worker=object())
    ls.before(core)
    assert ls.off
    ls.after(True)
