"""Image patch prefill_cap (D-128): anchor, idempotency, env gate, load limit."""

import pytest

from g4bench.patches import apply as A
from g4bench.patches import prefill_cap as P

# Minimal stand-in for vLLM v0.33.0 Scheduler.schedule's WAITING loop; the anchored lines are verbatim (1071-1074).
UPSTREAM = '''\
class Scheduler:
    def __init__(self, running, waiting):
        self.running, self.waiting = running, waiting
        self.num_waiting_for_streaming_input = 0
        self.max_num_active_reqs = 1000

    def schedule(self):
        scheduled_new_reqs, scheduled_resumed_reqs = [], []
        while self.waiting:
            if True:
                num_running = len(self.running) + self.num_waiting_for_streaming_input
                if num_running >= self.max_num_active_reqs:
                    break
                req = self.waiting.pop(0)
                scheduled_new_reqs.append(req)
                self.running.append(req)
        return scheduled_new_reqs
'''


def _run(monkeypatch, env, running, waiting):
    for k in (P.ENV, P.ENV_MAX_LOAD):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    out, changed = P.patch_text(UPSTREAM)
    assert changed
    ns = {}
    exec(compile(out, "sched.py", "exec"), ns)
    return ns["Scheduler"](list(range(running)), list(waiting)).schedule()


def test_registered_and_idempotent():
    assert "prefill_cap" in A.KNOWN
    out, _ = P.patch_text(UPSTREAM)
    assert P.patch_text(out) == (out, False)
    with pytest.raises(P.PatchError):
        P.patch_text(UPSTREAM.replace("max_num_active_reqs:", "max_num_running:"))


def test_unset_admits_all(monkeypatch):
    assert _run(monkeypatch, {}, 0, "abcdef") == list("abcdef")


def test_cap(monkeypatch):
    assert _run(monkeypatch, {P.ENV: "2"}, 0, "abcdef") == list("ab")


def test_load_limit(monkeypatch):
    env = {P.ENV: "2", P.ENV_MAX_LOAD: "16"}
    assert _run(monkeypatch, env, 4, "abcd") == list("ab")  # load 8 <= 16: capped
    assert len(_run(monkeypatch, env, 0, "x" * 20)) == 20  # load 20 > 16 at the check: uncapped
