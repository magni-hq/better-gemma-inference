"""Image patch admit_wait (D-126, closed-loop-dependent): anchors, idempotency, env gate, and the wait policy."""

import queue
import types

import pytest

from g4bench.patches import apply as A
from g4bench.patches import admit_wait as P

# Synthetic excerpt of vLLM v0.33.0 vllm/v1/engine/core.py: line 118 and the body of EngineCore.step (667-697)
# verbatim in the anchored parts, wrapped in a minimal class so the patched result executes.
UPSTREAM = '''\
from typing import TypeVar

_R = TypeVar("_R")  # Return type for collective_rpc


class EngineCore:
    def __init__(self, scheduler, outputs):
        self.scheduler = scheduler
        self._outputs = outputs

    def step(self):
        if not self.scheduler.has_requests():
            return {}, False
        scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
        future = self.model_executor.execute_model(scheduler_output, non_block=True)
        engine_core_outputs = self._outputs
        self._attach_weight_version(engine_core_outputs)

        return engine_core_outputs, scheduler_output.total_num_scheduled_tokens > 0
'''


def test_registered():
    assert "admit_wait" in A.KNOWN


def test_patch_idempotent_and_compiles():
    out, changed = P.patch_text(UPSTREAM, "/opt/g4patches/admit_wait.py")
    assert changed and out.count(P.MARKER) == 3
    compile(out, "core.py", "exec")
    again, changed2 = P.patch_text(out, "/opt/g4patches/admit_wait.py")
    assert again == out and not changed2


def test_anchor_missing_raises():
    with pytest.raises(P.PatchError):
        P.patch_text(UPSTREAM.replace("return {}, False", "return None"))


def test_env_unset_is_noop(monkeypatch):
    monkeypatch.delenv(P.ENV, raising=False)
    out, _ = P.patch_text(UPSTREAM)
    ns = {}
    exec(compile(out, "core.py", "exec"), ns)
    obj = ns["_g4_aw"]()
    assert type(obj).__name__ == "_G4AwOff"


class _Sched:
    def __init__(self, running=3):
        self.waiting, self.running = [], list(range(running))


class _Core:
    def __init__(self, running=3):
        self.scheduler = _Sched(running)
        self.input_queue = queue.Queue()

    def _handle_client_request(self, kind, req):
        if kind == "ADD":
            self.scheduler.waiting.append(req)


def _outs(*reasons):
    return {0: types.SimpleNamespace(outputs=[types.SimpleNamespace(finish_reason=r) for r in reasons])}


def test_count_finished():
    assert P.count_finished(_outs("length", None, "stop")) == 2
    assert P.count_finished({}) == 0


def test_waits_for_replacements():
    w, c = P.AdmitWait({P.ENV: "50"}), _Core()
    w.note(_outs("length", "length"))
    c.input_queue.put(("ADD", "r1"))
    c.input_queue.put(("ADD", "r2"))
    w.before(c)
    assert c.scheduler.waiting == ["r1", "r2"] and w.c["admitted"] == 1 and w.c["timeouts"] == 0


def test_no_wait_without_finish_or_with_waiting_or_too_many_running():
    w = P.AdmitWait({P.ENV: "50", P.ENV_MAX_RUNNING: "4"})
    c = _Core()
    w.note(_outs(None))
    w.before(c)
    assert w.c["waits"] == 0
    c.scheduler.waiting.append("x")
    w.note(_outs("length"))
    w.before(c)
    assert w.c["waits"] == 0
    c2 = _Core(running=5)
    w.note(_outs("length"))
    w.before(c2)
    assert w.c["waits"] == 0


def test_timeout_counts():
    w, c = P.AdmitWait({P.ENV: "1"}), _Core()
    w.note(_outs("length"))
    w.before(c)
    assert w.c["waits"] == 1 and w.c["timeouts"] == 1 and c.scheduler.waiting == []
