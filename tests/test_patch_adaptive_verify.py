"""Image patch adaptive_verify: anchors, rules, host split, graph candidates (CPU); ranking and device layout (torch)."""

import types

import pytest

from g4bench.config import EngineConfig
from g4bench.images import VLLM_PATCHES, VLLM_PATCHES_EXP
from g4bench.metadata import ENV_ALLOWLIST
from g4bench.patches import adaptive_verify as P
from g4bench.patches import apply as A

LEAD = "vllm-0.33.0-v2-lead-tree5-c4n25-b8704-pc2l16-tva-fmlp-sm-dkv8a-lmhq"
UPSTREAM = '''\
class LoRAModelRunnerMixin:
    pass


class GPUModelRunner(LoRAModelRunnerMixin):
    def initialize_kv_cache(self):
        self.cudagraph_manager = object()
        if self.cache_config.kv_sharing_fast_prefill and self.pcp_manager is None:
            self.fast_prefill = FastPrefillHelper(
                self.cudagraph_manager, self.max_num_tokens
            )
'''


def test_patch_applies_once_and_is_idempotent():
    out, changed = P.patch_text(UPSTREAM)
    assert changed and out.count(P.MARKER) == 2
    assert P.patch_text(out) == (out, False)
    compile(out, "model_runner.py", "exec")
    with pytest.raises(P.PatchError):
        P.patch_text(UPSTREAM.replace("FastPrefillHelper", "Other"))


def test_registered_and_gated(monkeypatch):
    assert P.NAME in A.KNOWN and P.NAME in VLLM_PATCHES_EXP and P.NAME not in VLLM_PATCHES
    assert P.ENV in ENV_ALLOWLIST
    monkeypatch.delenv(P.ENV, raising=False)
    ns: dict = {}
    exec(P.patch_text(UPSTREAM)[0], ns)
    ns["_g4_av_install"](None)      # unset: returns before touching the runner


def test_configs_differ_from_the_lead_only_in_the_chain_rule():
    lead = EngineConfig.load(LEAD)
    for sfx, ranges in (("av6", [(33, 4096)]), ("av7", [(33, 4096)]), ("av716", [(16, 16), (33, 4096)])):
        e = EngineConfig.load(f"{LEAD}-{sfx}")
        assert e.raw["image_patches"] == lead.raw["image_patches"] + [P.NAME]
        env = dict(e.env)
        rules = P.parse_rules(env.pop(P.ENV))
        assert env == dict(lead.env) and [(r.lo, r.hi) for r in rules] == ranges
        diff = [(a, b) for a, b in zip(lead.args, e.args) if a != b]
        assert len(diff) == 1 and all(f"[{r.lo},{r.hi},{r.k}]" in str(diff[0][1]) for r in rules)


def test_rules():
    r = P.parse_rules("33:4096:6:4, 16:16:12:8")
    assert [(x.lo, x.hi, x.k, x.per) for x in r] == [(16, 16, 12, 8.0), (33, 4096, 6, 4.0)]
    assert r[1].budget(64) == 256 and P.Rule(33, 64, 7, 4.5).budget(33) == 149
    for bad in ("33:64:6", "64:33:6:4", "33:64:6:7", "1:20:6:4,20:30:6:4"):
        with pytest.raises(ValueError):
            P.parse_rules(bad)


def test_pick_budget():
    r = P.parse_rules("33:4096:6:4")
    assert P.pick_budget(r, [6] * 64) == 256
    assert P.pick_budget(r, [6] * 40 + [0] * 3) == 160          # prefill rows carry no drafts
    assert P.pick_budget(r, [6] * 39 + [2]) == 160               # a request near its token limit
    assert P.pick_budget(r, [6] * 32) is None                    # below the rule
    assert P.pick_budget(r, [8] * 33) is None                    # drafted for another batch size
    assert P.pick_budget(r, [4] * 64) is None
    assert P.pick_budget(r, [25] + [6] * 40) is None             # a tree in the batch
    assert P.pick_budget(r, [6] + [1] * 63) is None              # nothing to trim (69 <= 256)
    assert P.pick_budget([], [6] * 64) is None and P.pick_budget(r, []) is None


def test_host_split_total_and_bound():
    for budget, caps in ((256, [6] * 64), (160, [6] * 39 + [2]), (7, [1, 6, 1]), (8, [1, 6, 1]), (3, [6, 6])):
        s = P.host_split(budget, caps)
        assert sum(s) == budget and all(0 <= a <= c for a, c in zip(s, caps))
        assert max(s) == min(max(caps), budget)
    with pytest.raises(ValueError):
        P.host_split(9, [1, 6, 1])


class _Desc(types.SimpleNamespace):
    pass


def test_graph_candidates_go_after_uniform_and_before_piecewise():
    rules = P.parse_rules("33:4096:6:4")
    shapes = P.capture_shapes(rules, 512)
    assert (64, 320, 7) in shapes and all(t <= 512 and n >= 33 for n, t, _ in shapes)
    uni = _Desc(cg_mode="FULL", num_tokens=320, uniform_token_count=5)
    pw = _Desc(cg_mode="PIECEWISE", num_tokens=320)
    m = types.SimpleNamespace(compilation_config=types.SimpleNamespace(max_cudagraph_capture_size=512),
                              max_num_reqs=1024, _capture_descs={"FULL": [uni]},
                              _candidates={(i, 0): [uni, pw] for i in range(1, 513)})
    descs = P.add_graphs(m, rules, "FULL", _Desc)
    toks = [d.num_tokens for d in m._capture_descs["FULL"]]
    assert toks == sorted(toks, reverse=True) and len(toks) == len(descs) + 1
    at = m._candidates[(320, 0)]
    assert at[0] is uni and at[-1] is pw and (at[1].num_reqs, at[1].num_tokens, at[1].max_query_len) == (64, 320, 7)
    for n in range(33, 97):       # every trimmed decode step finds the smallest graph that holds it
        i = n + rules[0].budget(n)
        c = [d for d in m._candidates[(i, 0)] if getattr(d, "max_query_len", None)]
        assert len(c) == 1 and c[0].num_reqs >= n and c[0].num_tokens >= i and c[0].num_reqs - n < 8
    assert m._candidates[(100, 0)] == [uni, descs[0], pw]


# ------------------------------------------------------------------------------------------------------- torch
def test_admit_is_the_best_prefix_set():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    for trial in range(20):
        R, K = 40, 7
        conf = torch.rand(R, K, generator=g) ** 0.2
        if trial % 3 == 0:
            conf[:10] = 1.0                       # ties at survival 1
            conf[10] = 0.0
            conf[11, 2] = float("nan")
        caps = torch.full((R,), K, dtype=torch.int32)
        caps[5], caps[6] = 0, 3                   # a prefill row and a short request
        budget = 120
        adm = P.admit(conf, caps, budget)
        assert int(adm.sum()) == budget and bool((adm <= caps).all()) and int(adm[5]) == 0
        # greedy reference: repeatedly take the request whose next slot has the highest survival
        s = torch.nan_to_num(conf, nan=0.0).cumprod(1).double()
        score = lambda i, n: float(s[i, n]) - 1e-6 * n
        ref = [0] * R
        for _ in range(budget):
            best = max((i for i in range(R) if ref[i] < int(caps[i])), key=lambda i: score(i, ref[i]))
            ref[best] += 1
        tot = lambda a: sum(score(i, n) for i in range(R) for n in range(int(a[i])))
        assert abs(tot(adm) - tot(ref)) < 1e-3


def _manager(torch, monkeypatch, n_max=64, depth=12, rules="33:64:6:4"):
    import sys

    fake = types.ModuleType("vllm.utils.torch_utils")
    fake.async_tensor_h2d = lambda a, device=None, dtype=None, out=None: torch.as_tensor(a).clone()
    if "vllm" not in sys.modules:
        try:
            import vllm.utils.torch_utils  # noqa: F401
        except ImportError:
            for name in ("vllm", "vllm.utils"):
                monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
            monkeypatch.setitem(sys.modules, "vllm.utils.torch_utils", fake)
    rs = types.SimpleNamespace(enable_adaptive_verification=False)
    runner = types.SimpleNamespace(model_state=types.SimpleNamespace(num_new_sampled_tokens_per_step=1),
                                   device=torch.device("cpu"), max_num_reqs=n_max, rejection_sampler=rs,
                                   input_buffers=types.SimpleNamespace(
                                       query_start_loc=torch.zeros(n_max + 1, dtype=torch.int32)))
    p1 = torch.zeros(n_max, depth)
    return P.Manager(runner, P.parse_rules(rules), p1), runner, p1


def test_manager_step_layout(monkeypatch):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    m, runner, p1 = _manager(torch, monkeypatch)
    n = 40
    reqs = [f"r{i}" for i in range(n)]
    slots = torch.arange(n) + 3
    g = torch.Generator().manual_seed(1)
    p1[:n] = torch.rand(n, 12, generator=g)
    m.record_confidences(None, types.SimpleNamespace(num_reqs=n, idx_mapping=slots))
    assert torch.equal(m.conf[slots], p1[:n, :6])
    # 40 verifying requests + 1 prefill request of 100 tokens (no drafts, last in the batch)
    sched = {r: 7 for r in reqs} | {"p": 100}
    drafts = {r: [0] * 6 for r in reqs}
    assert m.get_num_tokens(sched, drafts) == 40 + 160 + 100
    nd = np.array([6] * n + [0], np.int32)
    toks = np.array([7] * n + [100], np.int32)
    full_cu = np.concatenate([[0], np.cumsum(nd + 1)]).astype(np.int32)
    split, cu = m.compact_batch(nd, toks, full_cu)
    assert split.sum() == 300 and split[-1] == 100 and split.max() == 100 and split[:n].max() == 7 and cu is full_cu
    assert runner.rejection_sampler.enable_adaptive_verification
    idx = torch.cat([slots, torch.tensor([50])])
    cu_l, q, total, adm = m.reallocate_drafts([*reqs, "p"], idx)
    assert total == 160 and adm is None and cu_l.shape[0] == n + 2 and int(cu_l[-1]) == 160 + n + 1
    assert int(q[n]) == 200 and int(q[n + 1]) == 300 and bool((q[n + 1:] == 300).all())
    d = (q[1:n + 1] - q[:n]) - 1
    assert torch.equal(d, cu_l[1:n + 1] - cu_l[:n] - 1) and torch.equal(d, P.admit(p1[:n, :6],
                                                                                  torch.full((n,), 6), 160))
    # an untouched step: exact pass-through
    m.query_start_loc[:] = torch.arange(65)
    sched = {r: 5 for r in reqs}
    assert m.get_num_tokens(sched, {r: [0] * 4 for r in reqs}) == 200
    nd, toks = np.full(n, 4, np.int32), np.full(n, 5, np.int32)
    cu_np = np.arange(n + 1, dtype=np.int32) * 5
    a, b = m.compact_batch(nd, toks, cu_np)
    assert a is toks and b is cu_np and not runner.rejection_sampler.enable_adaptive_verification
    cu_l, q, total, adm = m.reallocate_drafts(reqs, slots)
    assert cu_l.tolist() == cu_np.tolist() and q is m.query_start_loc and q.tolist() == list(range(65)) and total == 160
    m.add_request(3)
    assert bool((m.conf[3] == 1).all())


def test_rejects_drafts_behind_a_prefill_row(monkeypatch):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    m, _, _ = _manager(torch, monkeypatch)
    m.budget = 160
    nd = np.array([6] * 20 + [0] + [6] * 20, np.int32)
    with pytest.raises(RuntimeError):
        m.compact_batch(nd, nd + 1, np.zeros(42, np.int32))


def test_interface_matches_the_installed_manager():
    pytest.importorskip("torch")
    av = pytest.importorskip("vllm.v1.worker.gpu.spec_decode.adaptive_verification")
    import inspect
    for name in ("add_request", "batches_to_profile", "set_initial_cost_curves", "get_num_tokens", "compact_batch",
                 "reallocate_drafts", "record_confidences"):
        up = inspect.signature(getattr(av.AdaptiveVerificationManager, name)).parameters
        assert list(up) == list(inspect.signature(getattr(P.Manager, name)).parameters), name
    from vllm.utils.torch_utils import async_tensor_h2d
    import numpy as np
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert async_tensor_h2d(np.arange(3, dtype=np.int32), device=dev).tolist() == [0, 1, 2]
