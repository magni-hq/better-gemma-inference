"""Image patch spec_stats (src/g4bench/patches) + draft-head candidate stats (mtp_draft_head_q) + the server.log
report (g4bench.spec_stats_report): anchors, idempotency, env gate, counter math, ranking. CPU only."""
import json
import os
import pathlib
import types

import pytest

from g4bench import spec_stats_report as R
from g4bench.config import EngineConfig
from g4bench.paths import REPO
from g4bench.patches import apply as A
from g4bench.patches import spec_stats as P

PATCH_DIR = REPO / "src" / "g4bench" / "patches"

# Runnable reduction of vLLM v0.33.0 vllm/v1/worker/gpu/model_runner.py: the five patch anchors (``class
# GPUModelRunner`` at 199, load_model 418-419, sample_tokens 2200-2202 and 2326, shutdown 2405-2407) are verbatim;
# the rest is stubbed. Set G4_VLLM_MODEL_RUNNER=<path to the pinned upstream file> to also run the anchor tests
# against the real 2519-line file.
EXCERPT = '''\
import torch

logger = None


class GPUModelRunner(LoRAModelRunnerMixin):
    def load_model(self):
        if True:
            if True:
                with self.ctx():
                    self.speculator.load_model(self.model)
                    eplb_models_added = self.eplb.maybe_register_speculator(
                        self.speculator, None, False
                    )

    def sample_tokens(self, hidden_states, input_batch, grammar_output):
        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states, input_batch, grammar_output
        )
        if self.speculator is not None:
            draft_tokens = self.speculator.propose()
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
        return sampler_output

    def shutdown(self) -> None:
        """Release GPU tensors (model weights, KV caches, workspace) so that
        memory is reclaimable when running in the same process."""
        torch.accelerator.synchronize()
'''


def _sources():
    srcs = [("excerpt", EXCERPT)]
    p = os.environ.get("G4_VLLM_MODEL_RUNNER")
    if p:
        srcs.append(("upstream", pathlib.Path(p).read_text(encoding="utf-8")))
    return srcs


@pytest.mark.parametrize("label,src", _sources())
def test_applies_exactly_once_and_is_idempotent(label, src):
    out, changed = P.patch_text(src, runtime_path="/opt/g4patches/spec_stats.py")
    assert changed and out.count(P.MARKER) == 5
    compile(out, label, "exec")
    for anchor, new in P.edits("/opt/g4patches/spec_stats.py"):
        assert out.count(new) == 1
    assert "/opt/g4patches/spec_stats.py" in out
    again, changed2 = P.patch_text(out, runtime_path="/opt/g4patches/spec_stats.py")
    assert again == out and not changed2


def test_refuses_missing_or_duplicated_anchor():
    with pytest.raises(P.PatchError):
        P.patch_text(EXCERPT.replace("torch.accelerator.synchronize()", "pass"))
    with pytest.raises(P.PatchError):
        P.patch_text(EXCERPT + "\n\nclass GPUModelRunner(LoRAModelRunnerMixin):\n    pass\n")
    out, _ = P.patch_text(EXCERPT)
    with pytest.raises(P.PatchError):
        P.patch_text(out.replace('        _g4_ss_hook("shutdown", self)  ' + P.MARKER + "\n", ""))


def _patched_namespace(runtime_path):
    out, _ = P.patch_text(EXCERPT, runtime_path=str(runtime_path))
    ns = {"LoRAModelRunnerMixin": object, "__name__": "patched_runner"}
    exec(compile(out, "patched", "exec"), ns)   # noqa: S102 - our own patched test source
    return ns


def test_hook_is_a_noop_without_env(monkeypatch, tmp_path):
    pytest.importorskip("torch")  # the patched model_runner namespace imports torch
    monkeypatch.delenv(P.ENV, raising=False)
    ns = _patched_namespace(tmp_path / "does_not_exist.py")   # never loaded when the gate is unset
    ns["_g4_ss_hook"]("verify", object())
    assert ns["_G4_SS"] == [None]


def test_hook_loads_runtime_by_path_with_env(monkeypatch, tmp_path):
    pytest.importorskip("torch")  # the patched model_runner namespace imports torch
    rt = tmp_path / "rt.py"
    rt.write_text("CALLS = []\ndef hook(event, *args):\n    CALLS.append(event)\n", encoding="utf-8")
    monkeypatch.setenv(P.ENV, "1")
    monkeypatch.delitem(__import__("sys").modules, "g4patch_runtime_spec_stats", raising=False)
    ns = _patched_namespace(rt)
    ns["_g4_ss_hook"]("bind", object())
    ns["_g4_ss_hook"]("verify", object(), 1, 2)
    assert ns["_G4_SS"][0].CALLS == ["bind", "verify"]
    __import__("sys").modules.pop("g4patch_runtime_spec_stats", None)


def test_registered_everywhere():
    from g4bench import images, metadata
    assert P.NAME in A.KNOWN and P.NAME in images.VLLM_PATCHES_EXP and P.NAME not in images.VLLM_PATCHES
    assert P.ENV in metadata.ENV_ALLOWLIST and P.ENV_EVERY in metadata.ENV_ALLOWLIST
    assert (PATCH_DIR / f"{P.NAME}.py").exists()
    mod = A.load_patch(P.NAME)
    assert mod.RELPATH == "v1/worker/gpu/model_runner.py" and mod.MODULE == "vllm"


def test_stats_config_is_lead_plus_patch():
    e, base = EngineConfig.load("vllm-0.33.0-v2-lead-stats"), EngineConfig.load("vllm-0.33.0-v2-lead-pfa4s")
    assert e.raw["image_patches"] == base.raw["image_patches"] + [P.NAME] and e.args == base.args
    env = dict(e.env)
    assert env.pop(P.ENV) == "1" and env.pop(P.ENV_EVERY) == "200" and env == dict(base.env)
    assert P.requested(e.env) and P.requested_every(e.env) == 200
    assert e.raw["admissibility"] == base.raw["admissibility"] and e.raw["role"] == "variant"


def test_env_parsing():
    assert not P.requested({}) and not P.requested({P.ENV: "0"}) and P.requested({P.ENV: "1"})
    assert P.requested_every({}) == P.DEFAULT_EVERY and P.requested_every({P.ENV_EVERY: "0"}) == 1
    with pytest.raises(ValueError):
        P.requested_every({P.ENV_EVERY: "x"})


# ------------------------------------------------------------------------------------------------- counter math
def test_counter_math_by_hand():
    np = pytest.importorskip("numpy")
    s = P.SpecStats(4)
    # rows: (ns, nr) -> a = ns - 1, n = a + nr
    #  r0: a=2 n=4 reject at 2, target = rank 2      r1: a=4 n=4 all accepted
    #  r2: a=0 n=4 reject at 0, target not in top-8  r3: ns=0 (prefill chunk, skipped)
    #  r4: a=1 n=2 reject at 1, target = rank 4      r5: a=0, n=0 (no drafts: final prefill chunk, skipped)
    ns = [3, 5, 1, 0, 2, 1]
    nr = [2, 0, 4, 0, 1, 0]
    cand = np.full((6, 8), -1)
    cand[0, :3] = [10, 11, 12]
    cand[1, :2] = [20, 21]
    cand[2, :8] = np.arange(30, 38)
    cand[4, :4] = [40, 41, 42, 43]
    dtok = [10, 20, 30, 0, 40, 0]
    tgt = [11, 99, 99, 0, 43, 0]
    p1 = np.array([[.9, .8, .3, .2], [.95, .9, .85, .8], [.1, .5, .5, .5],
                   [.5] * 4, [.7, .2, np.nan, np.nan], [.5] * 4])
    assert s.add(ns, nr, tgt=tgt, cand=cand, dtok=dtok, p1=p1) == 4
    snap = s.snapshot()
    assert snap["steps"] == 1 and snap["req_steps"] == 4 and snap["drafted"] == 14 and snap["accepted"] == 7
    assert snap["accept_len_hist"] == [1, 1, 1, 0, 1] and snap["num_drafts_hist"] == [0, 0, 1, 0, 3]
    assert snap["first_reject_hist"] == [1, 1, 1, 0] and snap["all_accepted"] == 1
    assert snap["depth_offered"] == [4, 4, 3, 3] and snap["depth_reached"] == [4, 3, 2, 1]
    assert snap["depth_accepted"] == [3, 2, 1, 1]
    assert snap["rank_hist"] == [0, 1, 1, 0, 1] and snap["draft_mismatch"] == 0 and snap["rank_na"] == 0
    assert snap["rank_by_depth"][2] == [0, 1, 0, 0, 0] and snap["rank_by_depth"][0] == [0, 0, 0, 0, 1]
    # accepted positions: r0 d0,d1 (.9,.8); r1 d0..3 (.95,.9,.85,.8); r4 d0 (.7) -> 7 values
    assert snap["p1_n"] == {"accepted": 7, "rejected": 3}
    assert snap["p1_mean_accepted"] == pytest.approx((.9 + .8 + .95 + .9 + .85 + .8 + .7) / 7)
    assert snap["p1_mean_rejected"] == pytest.approx((.3 + .1 + .2) / 3)
    assert sum(snap["p1_hist"]["accepted"]) == 7 and snap["p1_hist"]["rejected"][1] == 1
    assert snap["p1_by_depth"]["rejected"][0] == pytest.approx(.1)
    # a mismatching rank-1 candidate is counted; rows without candidates go to rank_na
    cand2 = cand.copy()
    cand2[0, 0] = 77
    cand2[2, :] = -1
    s.add(ns, nr, tgt=tgt, cand=cand2, dtok=dtok, p1=None)
    snap = s.snapshot(final=True)
    assert snap["draft_mismatch"] == 1 and snap["rank_na"] == 1 and snap["final"] and snap["steps"] == 2
    line = P.format_line(snap)
    assert line.startswith(P.LOG_PREFIX) and json.loads(line[len(P.LOG_PREFIX):]) == snap


def test_rank_buckets():
    assert [P.rank_bucket(r) for r in (1, 2, 3, 4, 5, 8, 0, 9)] == ["1", "2", "3-4", "3-4", "5-8", "5-8", ">8", ">8"]


# ------------------------------------------------------------------------------------------ draft-head ranking
def _dhq(fmt="int4", V=4096, D=128, seed=0, **kw):
    torch = pytest.importorskip("torch")
    from g4bench.patches import mtp_draft_head_q as Q
    g = torch.Generator().manual_seed(seed)
    W = (torch.randn(V, D, generator=g) * 0.05).to(torch.bfloat16)
    return torch, Q, Q.DraftHeadQ(W, fmt, k=32, use_triton=False, **kw), g


@pytest.mark.parametrize("fused", [False, True])
def test_draft_head_stats_rank1_is_the_drafted_token(fused):
    torch, Q, dhq, g = _dhq(fused=fused)
    assert dhq.stats is None
    step = torch.tensor(0, dtype=torch.int64)
    st = dhq.enable_stats(step, rows=8, depth=3)
    assert st["ids"].shape == (8, 3, 8) and st["p1"].shape == (8, 3)
    H = torch.randn(5, dhq.D, generator=g).to(torch.bfloat16)
    toks = []
    for j in range(3):
        step.fill_(j)
        toks.append(dhq.top_tokens(H * (1 + j)))
    for j in range(3):
        ids, vals, p1 = st["ids"][:5, j].long(), st["val"][:5, j], st["p1"][:5, j]
        assert torch.equal(ids[:, 0], toks[j])                       # rank 1 = the drafted token
        assert bool((vals[:, :-1] >= vals[:, 1:]).all())              # descending rescored logits
        assert bool(((ids >= 0) & (ids < dhq.V)).all()) and all(len(set(r.tolist())) == 8 for r in ids)
        assert bool(((p1 > 0) & (p1 <= 1)).all())
        exact = torch.nn.functional.linear((H * (1 + j)), dhq.weight).float()   # BF16 logits
        assert torch.allclose(exact.gather(1, ids), vals, atol=1e-2)
    assert bool((st["ids"][5:] == -1).all())                          # untouched rows


def test_stats_torch_ties_and_softmax():
    torch = pytest.importorskip("torch")
    from g4bench.patches import mtp_draft_head_q as Q
    W = torch.zeros(8, 4, dtype=torch.bfloat16)
    W[3, 0] = W[5, 0] = 1.0      # tie between ids 3 and 5 -> 3 first
    W[1, 0] = 0.5
    h = torch.tensor([[2.0, 0, 0, 0]], dtype=torch.bfloat16)
    cands = torch.tensor([[5, 1, 3, 0]])
    ids, vals, p1 = Q.stats_torch(h, W, cands, topn=6)
    assert ids.tolist() == [[3, 5, 1, 0, -1, -1]] and vals[0, :4].tolist() == [2.0, 2.0, 1.0, 0.0]
    e = torch.tensor([2.0, 2.0, 1.0, 0.0]).exp()
    assert p1.item() == pytest.approx((e[0] / e.sum()).item(), rel=1e-5)
    assert torch.equal(ids[:, 0], Q.rescore_torch(h, W, cands))


# --------------------------------------------------------------------------------------- collector end to end
def test_collector_end_to_end_on_cpu(monkeypatch):
    torch, Q, dhq, g = _dhq()
    depth, slots = 3, 6
    spec = types.SimpleNamespace(num_speculative_steps=depth, max_num_reqs=slots,
                                 current_draft_step=torch.tensor(0, dtype=torch.int64),
                                 model=types.SimpleNamespace(_g4_dhq=dhq))
    runner = types.SimpleNamespace(speculator=spec, max_num_reqs=slots, device=torch.device("cpu"),
                                   req_states=types.SimpleNamespace(
                                       draft_tokens=torch.zeros(slots, depth, dtype=torch.int64)))
    monkeypatch.setitem(P._STATE, "collector", None)
    monkeypatch.setitem(P._STATE, "disabled", False)
    lines = []
    monkeypatch.setattr(P.logger, "info", lambda fmt, *a: lines.append(fmt % a))
    P.hook("bind", runner)
    col = P._STATE["collector"]
    assert col is not None and col.dstats is dhq.stats
    # "propose" for a 2-request batch on slots [4, 1]: three draft steps through the draft head
    idx = torch.tensor([4, 1])
    H = torch.randn(2, dhq.D, generator=g).to(torch.bfloat16)
    drafts = torch.zeros(2, depth, dtype=torch.int64)
    for j in range(depth):
        spec.current_draft_step.fill_(j)
        drafts[:, j] = dhq.top_tokens(H * (1 + j))
    runner.req_states.draft_tokens[idx] = drafts
    batch = types.SimpleNamespace(num_reqs=2, idx_mapping=idx, num_draft_tokens=2 * depth)
    P.hook("proposed", runner, batch)
    assert torch.equal(col.slot_ids[4, :, 0].long(), drafts[0])
    # verify: request 0 accepts 1 then the target picks the draft's rank-2 candidate at depth 1;
    # request 1 accepts all 3 (+ bonus).
    rank2 = int(col.slot_ids[4, 1, 1])
    sampled = torch.tensor([[int(drafts[0, 0]), rank2, -1, -1], [int(drafts[1, 0]), int(drafts[1, 1]),
                                                               int(drafts[1, 2]), 7]])
    out = types.SimpleNamespace(sampled_token_ids=sampled)
    P.hook("verify", runner, batch, out, torch.tensor([2, 4], dtype=torch.int32),
           torch.tensor([2, 0], dtype=torch.int32))
    P.hook("shutdown", runner)
    snap = json.loads(lines[-1][len(P.LOG_PREFIX):])
    assert snap["final"] and snap["req_steps"] == 2 and snap["accept_len_hist"] == [0, 1, 0, 1]
    assert snap["first_reject_hist"] == [0, 1, 0] and snap["rank_hist"] == [0, 1, 0, 0, 0]
    assert snap["draft_mismatch"] == 0 and snap["p1_n"] == {"accepted": 4, "rejected": 1}
    assert col.done


def test_trace_round_trip_and_filter():
    w = P.TraceWriter(3, steps=2)
    assert w.add([5, 1, 2], [2, 0, 4], [2, 0, 0], [[1.0, 0.5, 0.25]] * 3) is None    # middle row: prefill chunk
    assert w.add([7], [1], [0], [[1.0, 1.0, 1.0]]) is None and len(w.rows) == 1        # no drafts: not a step
    line = w.add([0], [1], [3], [[float("nan"), 2.0, 0.1]])
    steps = list(P.read_trace(["INFO x " + line, "noise"]))
    assert [x[:, :3].tolist() for x in steps] == [[[5, 2, 2], [2, 4, 0]], [[0, 1, 3]]]
    assert steps[0][0, 3:].tolist() == [65535, 32768, 16384] and steps[1][0, 3:5].tolist() == [0, 65535]
    assert w.flush() is None and P.trace_requested({P.ENV_TRACE: "1"}) and not P.trace_requested({})


def test_collector_shares_already_bound_stats_buffers(monkeypatch):
    torch, Q, dhq, g = _dhq()
    step = torch.tensor(0, dtype=torch.int64)
    bound = dhq.enable_stats(step, 6, 2, P.TOPN)     # tree_spec's buffers, shallower than num_speculative_tokens
    spec = types.SimpleNamespace(num_speculative_steps=5, max_num_reqs=6, current_draft_step=step,
                                 model=types.SimpleNamespace(_g4_dhq=dhq))
    runner = types.SimpleNamespace(speculator=spec, max_num_reqs=6, device=torch.device("cpu"))
    monkeypatch.setattr(P.logger, "info", lambda *a: None)
    col = P.Collector(runner)
    assert dhq.stats is bound and col.dstats is bound and col.depth == col.stats.depth == 2
    col.proposed(types.SimpleNamespace(num_reqs=2, idx_mapping=torch.tensor([3, 0])))
    col.final()


def test_hook_never_raises(monkeypatch):
    monkeypatch.setitem(P._STATE, "collector", None)
    monkeypatch.setitem(P._STATE, "disabled", False)
    monkeypatch.setattr(P.logger, "exception", lambda *a, **k: None)
    P.hook("bind", types.SimpleNamespace(speculator=types.SimpleNamespace(num_speculative_steps="bad")))
    assert P._STATE["disabled"]
    P.hook("verify", None)        # disabled: returns at once


# ----------------------------------------------------------------------------------------------------- report
def _snap(**kw):
    s = P.SpecStats(4)
    s.add(**kw)
    return s.snapshot()


def test_report_parse_merge_derive(tmp_path):
    np = pytest.importorskip("numpy")
    cand = np.full((2, 8), -1)
    cand[:, :2] = [[5, 6], [8, 9]]
    a = _snap(ns=[1, 5], nr=[3, 0], tgt=[6, 0], cand=cand, dtok=[5, 8], p1=np.full((2, 4), .5))
    b = _snap(ns=[2], nr=[2], tgt=[1], cand=np.array([[3, 4, 1, -1, -1, -1, -1, -1]]), dtok=[3], p1=None)
    d1, d2 = tmp_path / "points" / "p1", tmp_path / "points" / "p2"
    d1.mkdir(parents=True)
    d2.mkdir(parents=True)
    (d1 / "server.log").write_text("noise\nINFO x g4bench spec_stats: {broken\n"
                                   f"INFO 11-19 [spec_stats.py] {P.format_line(a)}\n", encoding="utf-8")
    (d2 / "server.log").write_text(f"(EngineCore pid=1) INFO {P.format_line(b)}\n", encoding="utf-8")
    per_file, total = R.collect(tmp_path)
    assert len(per_file) == 2
    assert total["req_steps"] == 3 and total["accept_len_hist"] == [1, 1, 0, 0, 1] and total["rank_hist"] == [0, 1, 1,
                                                                                                             0, 0]
    d = R.derive(total)
    assert d["p_first_rejection"] == pytest.approx(2 / 3) and d["rank_given_rejection"]["rank2"] == pytest.approx(.5)
    assert d["gain_rank2_sibling"]["tokens_per_step"] == pytest.approx(2 / 3 * .5)
    assert d["gain_rank<=4_siblings"]["tokens_per_step"] == pytest.approx(2 / 3)
    assert d["tokens_per_step"] == pytest.approx((5 + 3) / 3)
    assert total["p1_mean_accepted"] == pytest.approx(.5) and total["p1_n"]["accepted"] == 4
    # deltas between cumulative snapshots of one server
    s = P.SpecStats(4)
    s.add([2], [1])
    first = s.snapshot()
    s.add([1], [3])
    dl = R.diff(s.snapshot(), first)
    assert dl["req_steps"] == 1 and dl["accept_len_hist"] == [1, 0, 0, 0, 0]
    assert R.main([str(tmp_path)]) == 0 and R.main([str(tmp_path), "--json", "--segments"]) == 0
    empty = tmp_path / "empty"
    empty.mkdir()
    assert R.main([str(empty)]) == 1
    assert "expected gain" in R.render("x", total)
