"""Image patch stagger_finish (D-101, closed-loop benchmark effect): anchors, idempotency, env gate, and the policy."""

import pytest

from g4bench.patches import apply as A
from g4bench.patches import stagger_finish as P

# Synthetic excerpt of vLLM v0.33.0 vllm/v1/core/sched/scheduler.py: lines 83-86 and 789-799 verbatim, wrapped in a
# minimal class so the patched result executes.
UPSTREAM = '''\
def init_logger(name):
    return None


class SchedulerInterface:
    pass


logger = init_logger(__name__)


class Scheduler(SchedulerInterface):
    def __init__(self, running, max_model_len):
        self.running = running
        self.max_model_len = max_model_len

    def schedule(self):
        defer_prefills = False
        if (
            not defer_prefills
            and any(not r.is_prefill_chunk for r in self.running)
        ):
            defer_prefills = True

        # First, schedule the RUNNING requests.
        req_index = 0
        while req_index < len(self.running):
            request = self.running[req_index]
            req_index += 1
        return {r.request_id: list(r.spec_token_ids) for r in self.running}
'''


class Req:
    def __init__(self, rid, prompt=100, out=0, max_tokens=1024, drafts=8, prefill=False, placeholders=0):
        self.request_id = rid
        self.num_prompt_tokens = prompt
        self.num_output_tokens = out
        self.max_tokens = max_tokens
        self.spec_token_ids = list(range(1, drafts + 1))
        self.is_prefill_chunk = prefill
        self.num_output_placeholders = placeholders
        self.num_tokens = prompt + out
        self.num_computed_tokens = self.num_tokens - 1 if out else prompt // 2

    def left(self, n):  # remaining length-bounded outputs
        self.num_output_tokens = self.max_tokens - n
        self.num_tokens = self.num_prompt_tokens + self.num_output_tokens
        self.num_computed_tokens = self.num_tokens - 1
        return self


def test_registered():
    assert P.NAME in A.KNOWN
    from g4bench import images as I
    from g4bench import metadata as M
    assert P.NAME in I.VLLM_PATCHES_EXP
    assert all(e in M.ENV_ALLOWLIST for e in P.ENVS)


def test_patch_anchors_idempotent_and_compiles():
    out, changed = P.patch_text(UPSTREAM)
    assert changed and out.count(P.MARKER) == 2
    assert P.patch_text(out) == (out, False)
    assert out.index("_g4_sf_hook(self)") < out.index("# First, schedule the RUNNING requests.")
    assert out.index("def _g4_sf_hook") < out.index("class Scheduler(")
    compile(out, "scheduler.py", "exec")
    with pytest.raises(P.PatchError):
        P.patch_text(UPSTREAM.replace("        req_index = 0\n", "        req_index = 1\n"))
    with pytest.raises(P.PatchError):
        P.patch_text(out.replace("        _g4_sf_hook(self)  " + P.MARKER + "\n", ""))


def _run(out, running, max_model_len=10**6):
    ns = {"__name__": "x"}
    exec(compile(out, "scheduler.py", "exec"), ns)  # noqa: S102 - synthetic excerpt
    return ns["Scheduler"](running, max_model_len).schedule()


def test_env_unset_is_upstream(monkeypatch):
    monkeypatch.delenv(P.ENV, raising=False)
    out, _ = P.patch_text(UPSTREAM)
    running = [Req("a").left(3), Req("b").left(3)]
    assert _run(out, running) == {"a": list(range(1, 9)), "b": list(range(1, 9))}


def test_env_set_trims_through_runtime(monkeypatch):
    monkeypatch.setenv(P.ENV, "1")
    monkeypatch.setenv(P.ENV_LOG_EVERY, "0")
    import sys
    sys.modules.pop("g4patch_runtime_" + P.NAME, None)
    out, _ = P.patch_text(UPSTREAM)
    running = [Req("a").left(5), Req("b").left(3), Req("c").left(100)]
    got = _run(out, running)
    assert got["b"] == list(range(1, 9))   # closest to finishing: kept
    assert got["a"] == [1, 2, 3]           # r=5 -> 3 drafts -> at most 4 tokens
    assert got["c"] == list(range(1, 9))   # cannot finish: untouched
    rt = sys.modules["g4patch_runtime_" + P.NAME]
    assert rt._STATE[0].c["trimmed"] == 1 and rt._STATE[0].c["drafts_cut"] == 5
    sys.modules.pop("g4patch_runtime_" + P.NAME, None)


def test_policy_single_or_no_finisher_untouched():
    assert P.plan([Req("a").left(9), Req("b").left(50)], 10**6) == ([], 1, 0)
    assert P.plan([Req("a").left(10), Req("b").left(10)], 10**6) == ([], 0, 0)  # 8 drafts + bonus = 9 < 10


def test_policy_tie_keeps_first_and_trims_rest():
    a, b, c = Req("a").left(4), Req("b").left(4), Req("c").left(4)
    trims, n, unav = P.plan([a, b, c], 10**6)
    assert n == 3 and unav == 0 and [(t.request_id, k) for t, k in trims] == [("b", 2), ("c", 2)]
    for r, k in trims:  # trimmed: max tokens this step = k + 1 < remaining
        assert k + 1 < 4


def test_policy_unstoppable_and_min_keep():
    a = Req("a", drafts=0).left(1)   # finishes with its bonus token whatever we do
    b = Req("b", drafts=0).left(1)
    c = Req("c").left(2)             # can be held only with 0 drafts
    trims, n, unav = P.plan([c, a, b], 10**6)
    assert n == 3 and unav == 1 and [(t.request_id, k) for t, k in trims] == [("c", 0)]
    trims, n, unav = P.plan([c, a, b], 10**6, min_keep=1)
    assert trims == [] and unav == 2


def test_policy_skips_prefill_async_and_honours_max_model_len():
    p = Req("p", prefill=True).left(2)
    q = Req("q", placeholders=3).left(2)
    s = Req("s", out=0)  # still prefilling (computed < tokens - 1)
    assert P.plan([p, q, s, Req("a").left(3)], 10**6) == ([], 1, 0)
    a, b = Req("a").left(500), Req("b").left(500)
    lim = a.num_tokens + 5  # both hit max_model_len in 5 tokens
    trims, n, _ = P.plan([a, b], lim)
    assert n == 2 and [(t.request_id, k) for t, k in trims] == [("b", 3)]


def test_stagger_counters_and_idle_flush(monkeypatch):
    t = [0.0]
    st = P.Stagger(environ={P.ENV_LOG_EVERY: "0"}, clock=lambda: t[0])
    logged = []
    monkeypatch.setattr(st, "log", lambda: (logged.append(st.line()), setattr(st, "dirty", False)))
    st.step([Req("a").left(3), Req("b").left(3)], 10**6)
    t[0] = 0.5
    st.step([Req("a").left(9), Req("b").left(50)], 10**6)
    assert not logged
    t[0] = 5.0
    st.step([], 10**6)
    assert len(logged) == 1 and '"steps_multi": 1' in logged[0] and '"trimmed": 1' in logged[0]
    assert st.c == dict(steps=3, steps_multi=1, trimmed=1, drafts_cut=7, unavoidable=0, max_finishers=2)


def test_tree_depth_cap():
    assert P.max_depth_from_env({}) == 0
    assert P.max_depth_from_env({"G4_TREE_BUDGETS": "25,45,64"}) == 12
    assert P.max_depth_from_env({"G4_TREE_BUDGETS": "25", "G4_TREE_DEPTH": "10"}) == 10
    assert P.max_depth_from_env({"G4_TREE_BUDGETS": "25", P.ENV_MAX_DEPTH: "7"}) == 7
    a, b = Req("a", drafts=25).left(20), Req("b", drafts=25).left(20)  # 25-node trees, depth <= 12: 13 tokens max
    trims, n, _ = P.plan([a, b], 10**6)  # uncapped: looks finishable, b loses 7 nodes for nothing
    assert n == 2 and [(t.request_id, k) for t, k in trims] == [("b", 18)]
    assert P.plan([a, b], 10**6, max_depth=12) == ([], 0, 0)
    a, b = Req("a", drafts=25).left(13), Req("b", drafts=25).left(10)
    trims, n, _ = P.plan([a, b], 10**6, max_depth=12)
    assert n == 2 and [(t.request_id, k) for t, k in trims] == [("a", 11)]  # 11-node prefix: depth <= 11 -> <= 12 tok
