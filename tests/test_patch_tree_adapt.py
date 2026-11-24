"""Image patch tree_adapt (D-149): anchors, idempotency, budget rules, history, and per-budget tree depths."""

import types

import pytest

from g4bench.patches import apply as A
from g4bench.patches import tree_adapt as P

# Minimal stand-in for vLLM v0.33.0 Scheduler; the anchored lines are verbatim.
UPSTREAM = '''\
class SchedulerInterface:
    pass


class Scheduler(SchedulerInterface):
    def __init__(self):
        self.requests = {}

    def schedule(self, num_scheduled_tokens, num_spec_tokens_to_schedule):
        scheduled_encoder_input_stats = None
        return num_spec_tokens_to_schedule

    def update(self, scheduler_output, generated):
        num_sampled = 1
        for req_id, generated_token_ids in generated.items():
            num_draft_tokens = 64
            if True:
                num_accepted = max(len(generated_token_ids) - num_sampled, 0)
'''


def _sched(monkeypatch, **env):
    for k in ("", "_ALPHA", "_INIT", "_LOG", "_TAIL"):
        monkeypatch.delenv(P.ENV + k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(P.ENV + k, v)
    ns = {"logger": types.SimpleNamespace(info=lambda *a: None)}
    exec(compile(P.patch_text(UPSTREAM)[0], "s.py", "exec"), ns)
    return ns["Scheduler"]()


def _update(s, **acc):
    out = types.SimpleNamespace(num_scheduled_tokens=dict.fromkeys(acc))
    s.update(out, {r: list(range(n + 1)) for r, n in acc.items()})


def test_registered_and_idempotent():
    assert "tree_adapt" in A.KNOWN
    out, changed = P.patch_text(UPSTREAM)
    assert changed and P.patch_text(out) == (out, False)
    with pytest.raises(P.PatchError):
        P.patch_text(UPSTREAM.replace("num_accepted =", "n_acc ="))


def test_unset_is_upstream(monkeypatch):
    s = _sched(monkeypatch)
    assert s.schedule({"a": 1}, 64) == 64
    _update(s, a=12)
    assert s.schedule({"a": 1}, 64) == 64 and not s._g4_ta.acc


def test_rules(monkeypatch):
    s = _sched(monkeypatch, **{"": "63>64@9, 63<40@3"})
    s.requests = {}
    assert s.schedule({"a": 1}, 63) == 63  # no history: init 6
    _update(s, a=12)
    assert s.schedule({"a": 1}, 63) == 64
    assert s.schedule({"a": 1}, 25) == 25  # other budgets untouched
    _update(s, a=2)
    assert s.schedule({"a": 1}, 63) == 40
    assert s.schedule({}, 63) == 63
    _update(s, a=12, b=10)
    assert s.schedule({"a": 1, "b": 1}, 63) == 64  # mean 11 over the batch


def test_tail(monkeypatch):
    s = _sched(monkeypatch, **{"": "63>64@9,63<62@3", "_TAIL": "8"})
    req = lambda out: types.SimpleNamespace(max_tokens=100, num_output_tokens=out)  # noqa: E731
    s.requests = {"a": req(0), "b": req(90)}
    s.schedule({"a": 1}, 63)
    _update(s, a=12, b=12)
    assert s.schedule({"a": 1}, 63) == 64
    assert s.schedule({"b": 1}, 63) == 62  # 10 left, 13 expected this step
    assert s.schedule({"a": 1, "b": 1}, 63) == 64  # one request still needs drafts
    s.requests["a"] = req(78)  # 22 - 1 - 12 = 9 left
    assert s.schedule({"a": 1}, 63) == 64
    s.requests["a"] = req(79)
    assert s.schedule({"a": 1}, 63) == 62


def test_context_rules(monkeypatch):
    s = _sched(monkeypatch, **{"": "25>27@8:4096,25>26@9"})
    s.requests = {"a": types.SimpleNamespace(num_tokens=100), "b": types.SimpleNamespace(num_tokens=9000)}
    s.schedule({"a": 1}, 25)
    _update(s, a=8, b=8)
    assert s.schedule({"a": 1}, 25) == 25 and s.schedule({"b": 1}, 25) == 27
    _update(s, a=12, b=12)
    assert s.schedule({"a": 1}, 25) == 26 and s.schedule({"a": 1, "b": 1}, 25) == 27


def test_alpha(monkeypatch):
    s = _sched(monkeypatch, **{"": "63>64@9", "_ALPHA": "0.5"})
    s.schedule({"a": 1}, 63)
    _update(s, a=4)
    _update(s, a=12)
    assert s._g4_ta.acc["a"] == 8 and s.schedule({"a": 1}, 63) == 63
    _update(s, a=12)
    assert s.schedule({"a": 1}, 63) == 64


def test_tree_config_depths():
    pytest.importorskip("torch")
    from g4bench.patches import tree_spec as T

    env = {"G4_TREE_BUDGETS": "25,63,64", "G4_TREE_DYN": "1", "G4_TREE_DEPTH": "12", "G4_TREE_DEPTHS": "64:20"}
    c = T.TreeConfig(env)
    assert (c.depth_of(64), c.depth_of(63), c.max_depth, c.cands) == (20, 12, 20, 4 + 19 * 16)
    with pytest.raises(ValueError):
        T.TreeConfig({**env, "G4_TREE_DEPTHS": "48:20"})
    assert T.TreeConfig({k: v for k, v in env.items() if k != "G4_TREE_DEPTHS"}).max_depth == 12
