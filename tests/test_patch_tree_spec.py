"""Tree speculation image patches (tree_spec / tree_attn / tree_draft / tree_draft_graphs): anchors and idempotency on
verbatim excerpts, the runtime's host logic (config, tree shapes, step rows, position rewrite, acceptance twin,
candidate placement, draft-row fix, capture routing), the verbatim kernel copies, launch signatures, wiring and
the engine configs. CPU only. Set G4_VLLM_SRC=<pinned vllm package dir> to also apply the whole patch chain to the
real upstream files (anchors + compile)."""
import ast
import importlib.util
import os
import pathlib
import random
import shutil
import sys
import types

import pytest

from g4bench.config import EngineConfig
from g4bench.images import VLLM_PATCHES, VLLM_PATCHES_EXP
from g4bench.paths import REPO
from g4bench.patches import apply as A
from g4bench.patches import tree_attn as PA
from g4bench.patches import tree_draft as PD
from g4bench.patches import tree_draft_graphs as PG
from g4bench.patches import tree_target_graphs as PT
from g4bench.patches import tree_spec as P

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

PATCH_DIR = REPO / "src" / "g4bench" / "patches"
KDIR = REPO / "kernels"


def _load_kernel_mod(name, fname):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, KDIR / fname)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


KT = _load_kernel_mod("tree_spec", "tree_spec.py")

# ------------------------------------------------------------------------------------------------ excerpts
RUNNER_EXCERPT = '''\
import torch


class LoRAModelRunnerMixin:
    pass


class GPUModelRunner(LoRAModelRunnerMixin):
    def load_model(self):
        if True:
            if True:
                with self.ctx():
                    self.speculator.load_model(self.model)
                    eplb_models_added = 1

    def sample(self, logits, input_batch, invalid_drafts):
        if input_batch.num_reqs == 0:
            sampler_output = None
        else:
            # Rejection sampling for spec decoding.
            assert self.rejection_sampler is not None
            assert self.speculator is not None
            sampler_output = self.rejection_sampler(
                logits,
                input_batch,
                # Draft logits are needed for probabilistic rejection sampling.
                self.speculator.draft_logits,
                invalid_drafts,
            )
        return sampler_output

    def execute_model(self, input_batch):
        if True:
            block_tables, slot_mappings = self.prepare_attn(input_batch)
            return block_tables

    def sample_tokens(self, hidden_states, input_batch, grammar_output, attn_metadata, num_spec_tokens):
        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states, input_batch, grammar_output
        )
        if self.speculator is not None:
            if True:
                draft_tokens = self.speculator.propose(
                    input_batch,
                    num_speculative_tokens=num_spec_tokens,
                    dp_sync_state=None,
                )
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
            self.draft_tokens_handler.set_draft_tokens(
                input_batch, draft_tokens[:, :num_spec_tokens]
            )
        return sampler_output
'''

ATTN_EXCERPT = '''\
logger = init_logger(__name__)


class TritonAttentionImpl:
    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output):
        key_cache = value_cache = None
        mm_prefix_range_tensor = attn_metadata.mm_prefix_range_tensor

        if attn_metadata.g4_pfa is not None:  # g4bench:prefill_attn_g4
            g4_rest = _g4_pfa().run_prefill(self, query, key_cache, value_cache, output, attn_metadata)
            if g4_rest is not None:
                if g4_rest.num_reqs == 0:
                    return output
                num_actual_tokens = g4_rest.num_tokens

        unified_attention(
            q=query,
            mm_prefix_clamp_sliding_window=getattr(
                layer, "mm_prefix_clamp_sliding_window", False
            ),
        )

        return output
'''

SPEC_EXCERPT = '''\
from typing import Any

logger = init_logger(__name__)


class S:
    def propose(self, input_batch, num_reqs, num_tokens_padded):
        prepare_prefill_inputs()

        if self.pcp_manager is not None:
            self.pcp_manager.prepare_draft_prefill(
                input_batch, self.input_buffers.input_ids[:num_tokens_padded]
            )

    def propose_decode(self, input_batch, num_reqs, num_speculative_tokens):
        prepare_decode_inputs(
            self.draft_tokens[:num_reqs, 0],
            advance_draft_positions=self.advance_draft_positions,
        )

        decode_batch_sync, num_batch_tokens = (
            None,
            num_reqs,
        )
        self.on_multi_step_decode_end(num_reqs)

        return self.draft_tokens[:num_reqs]

    def _generate_fused_drafts(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode,
        num_speculative_steps: int,
    ) -> None:
        idx_mapping = self.idx_mapping[:num_reqs]
        positions = self.input_buffers.positions[:num_reqs]
        query_start_loc = self.input_buffers.query_start_loc[: num_reqs + 1]

        for step in range(1, num_speculative_steps):
            pass

    def _g4_use_last_token_prefill(self, prefill_batch_desc, max_query_len, dummy_run, is_profile):
        on = True
        return (
            on
            and not dummy_run
            and prefill_batch_desc.cg_mode != CUDAGraphMode.FULL
            and self.prefill_cudagraph_manager is not None
            and int(max_query_len) > self.num_speculative_steps + 1
        )
'''

GRAPHS_EXCERPT = '''\
from dataclasses import dataclass


@dataclass(frozen=True)
class SpeculatorBatchDescriptor(BatchExecutionDescriptor):
    num_speculative_tokens: int = 0


class M:
    def capture(self, dense_schedule, descs):
        if True:
            self._capture_descs = {
                mode: [
                    (d, k)
                    for d in ds
                    for k in sorted(set(dense_schedule) - {0, 1}, reverse=True)
                ]
                for mode, ds in descs.items()
            }
            return self._capture_descs
'''


@pytest.mark.parametrize("mod,src", [(P, RUNNER_EXCERPT), (PA, ATTN_EXCERPT), (PD, SPEC_EXCERPT),
                                     (PG, GRAPHS_EXCERPT)])
def test_patch_applies_once_compiles_and_is_idempotent(mod, src):
    out, changed = mod.patch_text(src)
    assert changed and mod.MARKER in out
    compile(out, mod.NAME, "exec")
    again, changed2 = mod.patch_text(out)
    assert again == out and not changed2
    with pytest.raises(Exception):
        mod.patch_text(src.replace("logger = init_logger(__name__)\n", "").replace(
            "class GPUModelRunner(LoRAModelRunnerMixin):", "class X:").replace(
            "@dataclass(frozen=True)\n", ""))


def test_runner_edits_land_where_expected():
    out, _ = P.patch_text(RUNNER_EXCERPT, runtime_path="/opt/g4patches/tree_spec.py")
    assert "_G4_TREE_RUNTIME = '/opt/g4patches/tree_spec.py'" in out
    assert out.index('_g4_tree_hook("bind", self)') > out.index("self.speculator.load_model(self.model)")
    assert out.index('_g4_tree_hook("inputs"') > out.index("self.prepare_attn(input_batch)")
    assert '"sample", self, logits, input_batch, invalid_drafts\n            ) or self.rejection_sampler(' in out
    assert out.index('_g4_tree_hook("compact"') > out.index("hidden_states, input_batch, grammar_output")
    assert out.index('_g4_tree_hook("proposed"') < out.index("self.req_states.draft_tokens[input_batch.idx_mapping]")
    assert '"draft_steps", self, input_batch, num_spec_tokens\n                    )\n                    or num_spec_tokens,' \
        in out
    assert '_g4_tree_hook("handler_count", self, num_spec_tokens) or num_spec_tokens' in out


def test_runner_hooks_are_inert_without_env(monkeypatch):
    """Execute the patched excerpt's loader: G4_TREE_BUDGETS unset -> runtime None, every hook returns None."""
    monkeypatch.delenv(P.ENV, raising=False)
    out, _ = P.patch_text(RUNNER_EXCERPT, runtime_path=str(PATCH_DIR / "tree_spec.py"))
    ns = {"LoRAModelRunnerMixin": object}
    exec(compile(out.replace("import torch\n", ""), "runner", "exec"), ns)
    assert ns["_g4_tree_rt"]() is None and ns["_g4_tree_hook"]("sample", 1, 2, 3, 4) is None


def test_attn_and_draft_edits_use_prior_patch_text():
    out, _ = PA.patch_text(ATTN_EXCERPT)
    pre = out.index("g4_tree = None  # g4bench:tree_attn")
    assert pre < out.index("if attn_metadata.g4_pfa is not None:")
    assert out.count("_g4_tree_rt().attn_run(") == 3  # pure early return, pfa early return, final return
    assert out.rstrip().endswith("return output")
    sp, _ = PD.patch_text(SPEC_EXCERPT)
    assert sp.index('hook("fix_prefill"') < sp.index("if self.pcp_manager is not None:")
    assert sp.count("_g4_tree_last_row()") == 3  # def + two guard alternatives
    assert sp.index('"side_expand", self, input_batch, num_reqs, num_speculative_tokens') < sp.index(
        "decode_batch_sync, num_batch_tokens")
    assert sp.index('hook("side_restore", self, num_reqs)') < sp.index("return self.draft_tokens[:num_reqs]")
    assert sp.index("return _g4_tree_rt().side_decode(") < sp.index("idx_mapping = self.idx_mapping[:num_reqs]")


def test_draft_graph_ks_mapping(monkeypatch):
    out, _ = PG.patch_text(GRAPHS_EXCERPT)
    ns = {"BatchExecutionDescriptor": object}
    exec(compile(out, "graphs", "exec"), ns)
    f = ns["_g4_tree_draft_ks"]
    monkeypatch.delenv("G4_TREE_BUDGETS", raising=False)
    assert f([0, 48, 48, 12, 8, 4]) == {0, 48, 12, 8, 4}
    monkeypatch.setenv("G4_TREE_BUDGETS", "48")
    assert f([0, 48, 48, 12, 8, 4]) == {0, 12, 8, 4}
    monkeypatch.setenv("G4_TREE_DEPTH", "10")
    assert f([0, 48, 8]) == {0, 10, 8}
    assert f([0, 8]) == {0, 8, 10}                      # D is always captured (chain fallback)
    assert ns["M"]().capture([0, 48, 8], {"full": ["d"]}) == {"full": [("d", 10), ("d", 8)]}
    monkeypatch.setenv("G4_TREE_SIDE", "3")  # side chains: the budget selects the side-chain graphs, plus D
    assert f([0, 54, 12, 8]) == {0, 54, 12, 8, 10}


@pytest.mark.skipif(not os.environ.get("G4_VLLM_SRC"), reason="set G4_VLLM_SRC to the pinned vllm package dir")
def test_full_chain_on_upstream(tmp_path):
    pkg = tmp_path / "vllm"
    shutil.copytree(os.environ["G4_VLLM_SRC"], pkg)
    for name in ("mtp_draft_prefill_last", "splitk_per_group", "prefill_attn_g4", "spec_stats", "tree_spec",
                 "tree_attn", "tree_draft", "tree_draft_graphs"):
        A.apply(name, pkg)


# ------------------------------------------------------------------------------------------------ wiring
def test_registered_in_experimental_image_after_their_prerequisites():
    for name in (P.NAME, PA.NAME, PD.NAME, PG.NAME, PT.NAME):
        assert name in A.KNOWN and name in VLLM_PATCHES_EXP and name not in VLLM_PATCHES
        mod = A.load_patch(name)
        assert mod.MODULE == "vllm"
    order = list(VLLM_PATCHES_EXP)
    assert order.index("prefill_attn_g4") < order.index(PA.NAME)
    assert order.index("mtp_draft_prefill_last") < order.index(PD.NAME)
    assert order.index("spec_stats") < order.index(P.NAME)


@pytest.mark.parametrize("name,n,k,side", [("vllm-0.33.0-v2-lead-tree1", 48, 4, 0),
                                         ("vllm-0.33.0-v2-lead-tree1-k2", 24, 2, 0),
                                         ("vllm-0.33.0-v2-lead-tree2", 54, 2, 3),
                                         ("vllm-0.33.0-v2-lead-tree2-l2", 45, 2, 2)])
def test_tree_configs_are_lead_plus_tree(name, n, k, side):  # one budget at 1-2 requests
    import json
    e, base = EngineConfig.load(name), EngineConfig.load("vllm-0.33.0-v2-lead-pfa4s")
    assert e.raw["image_patches"] == base.raw["image_patches"] + [P.NAME, PA.NAME, PD.NAME, PG.NAME, PT.NAME]
    env = dict(e.env)
    assert env.pop(P.ENV) == str(n) and env.pop("G4_TREE_DEPTH") == "12"
    assert env.pop("G4_TREE_SIDE", "0") == str(side) and env == dict(base.env)
    assert env["G4_DRAFT_PREFILL_LAST"] == "1" and env["G4_DRAFT_HEAD_Q"]
    sc = lambda c: json.loads(next(a[1] for a in c.args if a[0] == "--speculative-config"))  # noqa: E731
    s, b = sc(e), sc(base)
    assert s["num_speculative_tokens"] == n and s["num_speculative_tokens_per_batch_size"][0] == [1, 2, n]
    assert s["num_speculative_tokens_per_batch_size"][1:] == [[3, 4, 12]] + b["num_speculative_tokens_per_batch_size"][1:]
    others = [a for a in e.args if a[0] != "--speculative-config"]
    assert others == [a for a in base.args if a[0] != "--speculative-config"]
    cfg = P.TreeConfig(e.env)
    assert cfg.budgets == (n,) and cfg.k == {n: k} and cfg.depth == 12 and cfg.side == side
    if side:
        assert len(P.side_template(12, side)[0]) == n  # the whole depth-12 side template


# ------------------------------------------------------------------------------------------------ config / shapes
def test_tree_config_validation():
    c = P.TreeConfig({P.ENV: "24, 48", "G4_TREE_SPLITS_GLOBAL": "4"})
    assert c.budgets == (24, 48) and c.k == {24: 2, 48: 4} and c.splits == {"global": "4", "sliding": "table"}
    assert c.min_split_tokens is None and c.log_every == 200
    for bad in ("", "12", "50", "108", "x"):
        with pytest.raises(ValueError):
            P.TreeConfig({P.ENV: bad})
    with pytest.raises(ValueError):
        P.TreeConfig({P.ENV: "24", "G4_TREE_SPLITS_SLIDING": "0"})


@pytest.mark.parametrize("k", [2, 4, 8])
def test_leaf_template_matches_reference_semantics(k):
    D = 12
    par = P.leaf_template(D, k)
    assert len(par) == 1 + D * k
    t = KT.Tree(list(range(len(par))), par)        # validates topological order
    assert t.depth[1:D + 1] == list(range(1, D + 1))
    for d in range(1, D + 1):
        sibs = [D + (d - 1) * (k - 1) + j + 1 for j in range(k - 1)]
        assert all(par[s] == d - 1 and t.depth[s] == d and not t.children(s) for s in sibs)
    depth, anc = P.depth_anc(par)
    assert depth == t.depth and anc == KT.ancestor_mask_words(t)


def test_step_rows_and_position_delta():
    tm = {24: P.Shape(P.leaf_template(12, 2))}
    chain = P.Shape(P.chain_parents(128))
    dep, par, anc, delta = P.step_rows([1, 0, 1], [24, 0, 24], [25, 13, 20], tm, chain)
    assert dep.shape == (58,) and anc.shape == (58, 4)
    assert dep[:25].tolist() == tm[24].depth.tolist() and dep[25:38].tolist() == list(range(13))
    assert dep[38:].tolist() == tm[24].depth[:20].tolist()          # truncated tree = node prefix
    assert (delta[25:38] == 0).all() and delta[:13].tolist() == [0] * 13 and delta[13] == 13 - 1
    assert par[25] == -1 and par[26] == 0
    with pytest.raises(RuntimeError):
        P.step_rows([1], [24], [26], tm, chain)


# ------------------------------------------------------------------------------------------------ runtime host
class _Buf:
    def __init__(self, n=64):
        self.positions = torch.arange(n, dtype=torch.int64) + 100
        self.input_ids = torch.arange(n, dtype=torch.int32) + 1000


def _runtime(budget="24"):
    rt = P.TreeRuntime(P.TreeConfig({P.ENV: budget}))
    mt, mr = 256, 8
    rt.depth_b = torch.zeros(mt, dtype=torch.int32)
    rt.parent_b = torch.full((mt,), -1, dtype=torch.int32)
    rt.anc_b = torch.zeros((mt, 4), dtype=torch.int32)
    rt.delta_b = torch.zeros(mt, dtype=torch.int64)
    rt.slot_kind = np.zeros(mr, dtype=np.int8)
    rt.slot_n = np.zeros(mr, dtype=np.int32)
    rt.width = 25
    rt.max_tree_reqs = 2
    rt.stage_host = torch.zeros((mt, 7), dtype=torch.int32)
    rt.stage_dev = torch.zeros((mt, 7), dtype=torch.int32)
    rt.rows_key = None
    rt.bound = True
    return rt


def _batch(nd, idx, extra_q=()):
    nd = np.asarray(list(nd) + [0] * len(extra_q), dtype=np.int32)
    q = np.asarray([x + 1 for x in nd[:len(nd) - len(extra_q)]] + list(extra_q), dtype=np.int32)
    return types.SimpleNamespace(num_reqs=len(nd), num_draft_tokens_per_req=nd, num_draft_tokens=int(nd.sum()),
                                 idx_mapping_np=np.asarray(idx), num_scheduled_tokens=q)


def test_inputs_routing_rows_and_positions():
    rt = _runtime()
    runner = types.SimpleNamespace(input_buffers=_Buf(128))
    # chain-only step (counts 12, no tree slots): upstream
    rt.inputs(runner, _batch([12], [0]))
    assert rt.step is P.NOT_TREE
    # tree slot 3 + chain slot 5 (both drafted), then a prefill
    rt.slot_kind[3], rt.slot_n[3] = 1, 24
    pos0 = runner.input_buffers.positions.clone()
    rt.inputs(runner, _batch([24, 12], [3, 5], extra_q=[30]))
    st = rt.step
    assert isinstance(st, P.TreeStep) and st.n_tree == 2 and not st.pure and st.max_nodes == 25 and st.sample_tree
    tmpl = rt.templates[24]
    assert rt.depth_b[:25].tolist() == tmpl.depth.tolist() and rt.parent_b[:25].tolist() == tmpl.parent.tolist()
    shift = torch.arange(25) - torch.from_numpy(tmpl.depth).long()
    assert torch.equal(runner.input_buffers.positions[:25], pos0[:25] - shift)
    assert torch.equal(runner.input_buffers.positions[25:], pos0[25:])  # chain + prefill rows untouched
    assert rt.max_path == 13
    # steady state: same shapes -> no restaging, the position shift still applies to fresh positions
    rt.depth_b[0] = 99  # sentinel: must survive (cache hit means no copy)
    runner.input_buffers = _Buf(128)
    rt.inputs(runner, _batch([24, 12], [3, 5], extra_q=[30]))
    assert rt.depth_b[0].item() == 99 and torch.equal(runner.input_buffers.positions[:25], pos0[:25] - shift)
    rt.depth_b[0] = 0
    # budget count without tree slot (graph consistency): routed, upstream sampler
    rt.slot_kind[:] = 0
    rt.inputs(runner, _batch([24], [1]))
    assert isinstance(rt.step, P.TreeStep) and rt.step.pure and not rt.step.sample_tree
    with pytest.raises(RuntimeError):
        rt.slot_kind[2] = 1
        rt.inputs(runner, _batch([0, 24], [4, 2]))  # drafts not leading the batch


def test_attn_plan_capture_rule_and_draft_layers():
    rt = _runtime("24,48")
    md = types.SimpleNamespace(max_query_len=49, seq_lens=torch.zeros(3))
    target, draft = types.SimpleNamespace(), types.SimpleNamespace(kv_sharing_target_layer_name="x")
    rt.step = None
    p = rt.attn_plan(None, target, md)
    assert p.pure and p.n_tree == 3 and p.max_nodes == 49
    assert rt.attn_plan(None, draft, md) is None
    assert rt.attn_plan(None, target, types.SimpleNamespace(max_query_len=13, seq_lens=torch.zeros(3))) is None
    rt.step = P.NOT_TREE
    assert rt.attn_plan(None, target, md) is None


def test_proposed_places_candidates_and_flags_slots():
    rt = _runtime("24")
    n, D = 2, 12
    ids = torch.full((8, D, 8), -1, dtype=torch.int32)
    ids[:n, :, 0] = torch.arange(D)[None, :] + 1           # rank 1 = chain
    ids[:n, :, 1] = torch.arange(D)[None, :] + 500         # rank 2
    ids[1, 3, 1] = -1                                       # missing candidate
    rt.dstats = {"ids": ids}
    rt.propose_tree, rt.propose_n = True, 24
    draft = torch.zeros((n, 24), dtype=torch.int64)
    draft[:, :D] = torch.arange(D) + 1
    rt.proposed(None, types.SimpleNamespace(num_reqs=n, idx_mapping_np=np.array([4, 6])), draft, 24)
    assert draft[0, D:].tolist() == list(range(500, 512))
    assert draft[1, D + 3].item() == draft[1, 3].item()     # inert duplicate of the chain token
    assert rt.slot_kind[[4, 6]].tolist() == [1, 1] and rt.slot_n[4] == 24
    t = KT.Tree([0] + draft[0].tolist(), P.leaf_template(12, 2))  # distinct siblings -> valid tree
    assert t.n == 25
    rt.propose_tree = False
    rt.proposed(None, types.SimpleNamespace(num_reqs=1, idx_mapping_np=np.array([4])), draft, 12)
    assert rt.slot_kind[4] == 0


def test_draft_steps_eligibility():
    rt = _runtime("24")
    temp = np.zeros(8, dtype=np.float32)
    ss = types.SimpleNamespace(temperature=types.SimpleNamespace(np=temp), num_logprobs=np.full(8, -1))
    runner = types.SimpleNamespace(sampler=types.SimpleNamespace(sampling_states=ss,
                                                                 needs_logits_processing=np.zeros(8, bool)))
    b = types.SimpleNamespace(num_reqs=2, idx_mapping_np=np.array([0, 1]), has_structured_output_reqs=False)
    assert rt.draft_steps(runner, b, 12) is None and not rt.propose_tree
    assert rt.draft_steps(runner, b, 24) == 12 and rt.propose_tree and rt.propose_n == 24
    temp[1] = 0.7
    assert rt.draft_steps(runner, b, 24) == 12 and not rt.propose_tree and rt.propose_fill == 24  # padded chain
    draft = torch.zeros((2, 24), dtype=torch.int64)
    draft[:, :12] = torch.arange(12) + 5
    draft[:, 12:] = -1                                     # stale pads from an earlier chain step
    rt.proposed(None, types.SimpleNamespace(num_reqs=2, idx_mapping_np=np.array([0, 1])), draft, 24)
    assert (draft[:, 12:] == 16).all() and rt.slot_kind[[0, 1]].tolist() == [0, 0] and rt.propose_fill == 0
    temp[1] = 0.0
    ss.num_logprobs[0] = 2                                 # logprobs are supported on tree steps
    assert rt.draft_steps(runner, b, 24) == 12 and rt.propose_tree
    b3 = types.SimpleNamespace(num_reqs=3, idx_mapping_np=np.array([0, 1, 2]), has_structured_output_reqs=False)
    assert rt.draft_steps(runner, b3, 24) == 12 and not rt.propose_tree


def test_fix_prefill_points_draft_row_at_accepted_leaf():
    rt = _runtime("24")
    rt.verified_tree, rt.n_draft = True, 2
    # request 0: tree, accepted path 0 -> 1 -> 14 (a sibling, a = 2); request 1: chain prefix a = 1; request 2:
    # non-draft (prefill) row untouched
    path = torch.zeros((3, 25), dtype=torch.int32)
    path[0, :3] = torch.tensor([0, 1, 14])
    path[1, :2] = torch.tensor([0, 1])
    acc = torch.tensor([2, 1, 0], dtype=torch.int32)
    ctx = torch.tensor([50, 70, 90], dtype=torch.int32)
    rt.last = (path, acc, ctx)
    qsl = torch.tensor([0, 25, 50, 80], dtype=torch.int32)
    buf = _Buf(128)
    lti = torch.tensor([0 + 2, 25 + 1, 79], dtype=torch.int64)   # upstream: q0 + query_len - num_rejected - 1
    buf.input_ids[lti] = torch.tensor([7, 8, 9], dtype=torch.int32)  # bonus / next tokens written upstream
    spec = types.SimpleNamespace(last_token_indices=lti, input_buffers=buf)
    rt.fix_prefill(spec, types.SimpleNamespace(query_start_loc=qsl), 3)
    assert lti.tolist() == [14, 26, 79]
    assert buf.input_ids[14].item() == 7 and buf.input_ids[26].item() == 8 and buf.input_ids[79].item() == 9
    assert buf.positions[14].item() == 52 and buf.positions[26].item() == 71


# ------------------------------------------------------------------------------------------------ acceptance
def test_accept_reference_matches_tree_walk_and_greedy_counts():
    rnd = random.Random(3)
    D, k = 12, 3
    par = P.leaf_template(D, k)
    reqs = []
    for r in range(5):
        T = len(par) if r != 3 else 20                      # one truncated tree
        toks = [rnd.randrange(4) for _ in range(T)]
        # distinct siblings: sibling j of chain depth d gets a token different from the chain token
        for d in range(1, D + 1):
            for j in range(k - 1):
                i = D + (d - 1) * (k - 1) + j + 1
                if i < T:
                    toks[i] = 10 + j + (toks[d] % 1) * 0
        argmax = [rnd.choice([toks[min(i + 1, T - 1)], 10, 11, 99]) for i in range(T)]
        reqs.append((toks, argmax, T))
    reqs.append(([5], [42], 1))                              # non-draft request (one logits row)
    cu_l, cu_q, tok, am, prow = [0], [0], [], [], []
    for toks, argmax, T in reqs:
        cu_l.append(cu_l[-1] + T)
        cu_q.append(cu_q[-1] + T)
        tok += toks
        am += argmax
        prow += par[:T] if T > 1 else [-1]
    sampled, ns, path, acc = P.accept_reference(am, tok, cu_l, cu_q, prow, 25)
    for r, (toks, argmax, T) in enumerate(reqs):
        t = KT.Tree(toks, par[:T] if T > 1 else [-1])
        p_ref, out_ref = KT.accept_greedy(t, argmax)
        a = len(p_ref) - 1
        assert int(acc[r]) == a and int(ns[r]) == a + 1
        assert sampled[r, :a + 1].tolist() == out_ref and path[r, :a + 1].tolist() == p_ref


def test_leaf_tree_decoding_equals_greedy():
    """End to end with the runtime's acceptance twin and leaf trees: emitted stream == plain greedy decoding."""
    def target(prefix):
        return (sum((i + 5) * x for i, x in enumerate(prefix[-5:])) * 40503 >> 3) % 9

    D, k = 12, 3
    par = P.leaf_template(D, k)
    seq, steps = [1, 4, 2], 0
    greedy = list(seq)
    while len(greedy) < 150:
        greedy.append(target(greedy))
    while len(seq) < 150:
        rnd = random.Random(len(seq))
        root, committed = seq[-1], seq[:-1]
        chain = []
        for _ in range(D):  # imperfect draft: right 70 % of the time; rank 2 = the truth otherwise
            truth = target(seq + chain)
            chain.append(truth if rnd.random() < 0.7 else (truth + 1) % 9)
        toks = [root] + chain
        for d in range(1, D + 1):
            truth = target(seq + chain[:d - 1])
            cands = [x for x in [truth, (truth + 2) % 9, (truth + 3) % 9, (truth + 4) % 9] if x != chain[d - 1]]
            toks += cands[:k - 1]
        t = KT.Tree(toks, par)
        am = [target(committed + [root] + t.path_tokens(i)) for i in range(t.n)]
        sampled, ns, _, _ = P.accept_reference(am, toks, [0, t.n], [0, t.n], par, D + 2)
        seq += sampled[0, :int(ns[0])].tolist()
        steps += 1
    assert seq[:150] == greedy[:150] and steps < 60


# ------------------------------------------------------------------------------------------------ kernels
def _fn_src(path, name):
    tree = ast.parse(pathlib.Path(path).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.dump(node)
    raise AssertionError(f"{name} not in {path}")


@pytest.mark.parametrize("name,src", [("_tree_attn_partial", "tree_verify_attn.py"),
                                      ("_tree_kv_compact", "tree_kv_compact.py")])
def test_runtime_kernels_are_verbatim_copies(name, src):
    assert _fn_src(PATCH_DIR / "tree_spec.py", name) == _fn_src(KDIR / src, name)


def test_runtime_launches_pass_exactly_the_kernel_parameters():
    tree = ast.parse((PATCH_DIR / "tree_spec.py").read_text(encoding="utf-8"))
    params = {n.name: [a.arg for a in n.args.args] for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    seen = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript)
                and isinstance(node.func.value, ast.Name) and node.func.value.id.startswith("_tree_")):
            k = node.func.value.id
            kw = [x.arg for x in node.keywords if x.arg not in ("num_warps", "num_stages")]
            assert len(node.args) + len(kw) == len(params[k]) and params[k][len(node.args):] == kw, k
            seen.add(k)
    assert seen == {"_tree_attn_partial", "_tree_kv_compact", "_tree_accept"}
    assert "_tree_attn_merge" not in params  # merge fused into the partial kernel (last-arriving split)


def test_runtime_variant_table_matches_kernel_lab():
    TV = _load_kernel_mod("g4_tree_verify_attn_p", "tree_verify_attn.py")
    lab = {**TV.GLOBAL_VARIANTS, **TV.SLIDING_VARIANTS}
    assert set(lab) == set(P.VARIANTS)
    for n, v in lab.items():
        assert P.VARIANTS[n] == (v.block_m, v.block_n, v.block_d, v.block_dv, v.num_warps, v.num_stages)


def test_auto_splits():
    g = P.VARIANTS["g_m32_n32_d512"]
    s = P.VARIANTS["s_m32_n32_d256"]
    assert P.auto_splits(1, 1, 13, 16, 512, g, 188) == 16          # chain-sized: many splits (device min_per trims)
    assert P.auto_splits(1, 1, 49, 16, 512, g, 188) == 8
    assert P.auto_splits(2, 1, 49, 16, 512, g, 188) == 4
    assert P.auto_splits(2, 8, 49, 2, 256, s, 188) == 4
    assert P.auto_splits(64, 8, 49, 2, 256, s, 188) == 1
    c = P.TreeConfig({P.ENV: "48"})
    assert c.splits == {"global": "table", "sliding": "table"} and c.variant == {"global": "", "sliding": ""}
    assert P.TreeConfig({P.ENV: "48", "G4_TREE_SPLITS_GLOBAL": "auto"}).splits["global"] == "auto"


def test_layer_shapes_from_attention_impls():
    """bind() reads head counts / head dims from the attention layers (Gemma 4's HF config raises on global reads)."""
    def lay(kvh, hd, sw, shared=None):
        impl = types.SimpleNamespace(num_kv_heads=kvh, head_size=hd, num_heads=16, sliding_window=sw)
        return types.SimpleNamespace(impl=impl, kv_sharing_target_layer_name=shared)
    ctx = {"l0": lay(8, 256, (1023, 0)), "l5": lay(1, 512, (-1, -1)), "l6": lay(8, 256, (1023, 0)),
           "draft": lay(4, 128, (-1, -1), shared="l5"), "other": types.SimpleNamespace()}
    shapes, h = P.layer_shapes(ctx)
    assert shapes == {"global": (1, 512, 16), "sliding": (8, 256, 16)} and h == 16
    assert P.layer_shapes({"x": lay(1, 512, None)})[0]["global"] == (1, 512, 16)
    assert P.layer_shapes({})[0] == P.GEMMA4_SHAPES
    with pytest.raises(RuntimeError):
        P.layer_shapes({"a": lay(8, 256, (1023, 0)), "b": lay(4, 256, (1023, 0))})
    src = (PATCH_DIR / "tree_spec.py").read_text(encoding="utf-8")
    assert "hf_text_config" not in src and "hf_config" not in src


# ------------------------------------------------------------------------------------------------ side chains
@pytest.mark.parametrize("L", [1, 2, 3, 4])
def test_side_template_matches_static_template_and_row_rotation(L):
    D = 12
    par, src = P.side_template(D, L)
    ref = KT.static_template(D, L)
    assert par == [p for p, _ in ref] and [r for *_, r in src] == [r for _, r in ref]
    t = KT.Tree(list(range(len(par) + 1)), [-1] + par)
    depth = t.depth
    for i, (j, b, rank) in enumerate(src, start=1):
        assert j == depth[i] - 1                      # produced by the pass that reaches its depth
        if rank == 1 or i <= D:                       # chain node / rank-2 sibling: the chain row
            assert b == 0
        else:                                         # side node: the rotating side row of its chain
            assert 1 <= b <= L
    seen = set()
    for j, b, rank in src:                            # one node per (pass, row, rank)
        assert (j, b, rank) not in seen
        seen.add((j, b, rank))
    trunc, _ = P.side_template(D, L, 30)
    assert trunc == par[:30]
    c = P.TreeConfig({P.ENV: str(len(par)), "G4_TREE_SIDE": str(L)})
    assert c.rows_per_req == 1 + L
    with pytest.raises(ValueError):
        P.TreeConfig({P.ENV: str(len(par) + 1), "G4_TREE_SIDE": str(L)})


class _FakeSpec:
    """Recurrent fake draft: a row output hidden encodes (parent path + input token); its distribution is a fixed
    pseudo-random top-8 per path, written to the stats buffers at [row, current step] like DraftHeadQ stats."""

    def __init__(self, rt, hidden=4):
        self.rt, self.paths, self.ids_of = rt, [()], {(): 0}
        self.input_buffers = types.SimpleNamespace(
            input_ids=torch.zeros(64, dtype=torch.int32), positions=torch.zeros(64, dtype=torch.int64),
            seq_lens=torch.zeros(64, dtype=torch.int32), query_start_loc=torch.zeros(65, dtype=torch.int32))
        self.hidden_states = torch.zeros(64, hidden)
        self.idx_mapping = torch.zeros(64, dtype=torch.int64)
        self.sample_src_positions = torch.zeros(64, dtype=torch.int64)
        self.draft_tokens = torch.zeros(64, 128, dtype=torch.int64)
        self.current_draft_step = torch.zeros((), dtype=torch.int64)
        self.block_tables = types.SimpleNamespace(input_block_tables=[torch.arange(64 * 3).view(64, 3).int()],
                                                  compute_slot_mappings=lambda *a: None)
        self.temperature = self.seeds = self.draft_logits = None

    def topk(self, path):
        r = random.Random(hash(path) & 0xFFFFFF)
        return r.sample(range(100, 400), 8)

    def pid(self, path):
        if path not in self.ids_of:
            self.ids_of[path] = len(self.paths)
            self.paths.append(path)
        return self.ids_of[path]

    def root(self, R):  # what the 1-row draft prefill leaves behind (pass 0 at rows 0..R-1)
        for r in range(R):
            self.hidden_states[r, 0] = 0
            top = self.topk(())
            self.rt.dstats["ids"][r, 0, :] = torch.tensor(top, dtype=torch.int32)
            self.draft_tokens[r, 0] = top[0]

    def _update_draft_decode_metadata(self, md, n):
        pass

    def _prepare_eplb_forward(self, n):
        pass

    def _run_model(self, num_tokens, md, sm, ntad, mode):
        h = torch.zeros(num_tokens, self.hidden_states.shape[1])
        for i in range(num_tokens):
            parent = self.paths[int(self.hidden_states[i, 0])]
            h[i, 0] = self.pid(parent + (int(self.input_buffers.input_ids[i]),))
        return h, h

    def sample_draft(self, hs, ssp, idx, temp, seeds, step, logits):
        j = int(step)
        for i in range(hs.shape[0]):
            self.rt.dstats["ids"][i, j, :] = torch.tensor(self.topk(self.paths[int(hs[i, 0])]), dtype=torch.int32)


@pytest.mark.parametrize("L,R,S", [(2, 1, 1), (3, 2, 1), (1, 2, 1), (4, 1, 1), (2, 2, 2), (3, 1, 3)])
def test_side_chain_draft_rows_build_the_template_tree(L, R, S):
    """side_expand -> side_decode -> side_restore on a fake recurrent draft must give exactly the tree whose node i
    is the rank-r candidate of the draft distribution after its parent path (r from the template)."""
    D = 12
    par, src = P.side_template(D, L, sibs=S)
    N = min(len(par), 127)
    par, src = par[:N], src[:N]
    rt = P.TreeRuntime(P.TreeConfig({P.ENV: str(N), "G4_TREE_SIDE": str(L), "G4_TREE_SIBS": str(S)}))
    rt.bound, rt.propose_tree, rt.propose_n, rt.max_tree_reqs = True, True, N, 2
    rt.dstats = {"ids": torch.full((64, D, 8), -1, dtype=torch.int32)}
    rt.side_idx = {}
    B = rt.cfg.rows_per_req
    spec = _FakeSpec(rt)
    spec.root(R)
    spec.input_buffers.positions[:R] = torch.tensor([50 + r for r in range(R)])
    spec.input_buffers.seq_lens[:R] = torch.tensor([51 + r for r in range(R)], dtype=torch.int32)
    spec.idx_mapping[:R] = torch.tensor([7 + r for r in range(R)])
    ub = torch.tensor([60 + r for r in range(R)], dtype=torch.int32)
    batch = types.SimpleNamespace(seq_lens_cpu_upper_bound=ub)
    rows = rt.side_expand(spec, batch, R, N)
    assert rows == R * B
    assert spec.idx_mapping[:rows].tolist() == [7 + r for r in range(R) for _ in range(B)]
    assert spec.input_buffers.seq_lens[:rows].tolist() == [51 + r for r in range(R) for _ in range(B)]
    assert spec.input_buffers.positions[:rows].tolist() == [50 + r for r in range(R) for _ in range(B)]
    assert spec.input_buffers.query_start_loc[:rows + 2].tolist() == list(range(rows + 1)) + [rows]
    if R > 1:
        assert spec.block_tables.input_block_tables[0][B].tolist() == [3, 4, 5]
    assert batch.seq_lens_cpu_upper_bound.tolist() == [60 + r for r in range(R) for _ in range(B)]
    rt.side_decode(spec, rows, rows, None, None, None, None, N)
    assert rt.side_restore(spec, rows) == R and batch.seq_lens_cpu_upper_bound is ub
    for r in range(R):
        toks = spec.draft_tokens[r, :N].tolist()
        tree = [None] + toks
        path = {0: ()}
        for i in range(1, N + 1):
            p = par[i - 1]
            path[i] = path[p] + (tree[i],)
            assert tree[i] == spec.topk(path[p])[src[i - 1][2]], (r, i)
        KT.Tree([0] + toks, [-1] + par)  # distinct siblings
    # not a side step: unchanged counts
    rt.propose_tree = False
    assert rt.side_expand(spec, batch, R, N) == R and rt.side_restore(spec, R) == R


def test_shape_table_lookup_overrides_and_workspace_views():
    rt = P.TreeRuntime(P.TreeConfig({P.ENV: "48"}))
    rt.sms, rt.shape_cfg = 188, {}
    g, s_ = P.VARIANTS["g_m16_n32_d512"], P.VARIANTS["s_m64_n32_d256"]
    assert rt._shape("global", 1, 49, 16, 1, 512) == (g, 16, 64)
    assert rt._shape("global", 1, 13, 16, 1, 512) == (P.VARIANTS["g_m32_n32_d512"], 8, 64)
    assert rt._shape("sliding", 2, 49, 2, 8, 256) == (s_, 4, 64)
    assert rt._shape("sliding", 1, 45, 2, 8, 256) == (P.VARIANTS["s_m16_n32_d256"], 4, 128)
    v, sp, mp = rt._shape("global", 3, 49, 16, 1, 512)    # beyond the table: default variant, auto splits
    assert v == P.VARIANTS["g_m32_n32_d512"] and sp == P.auto_splits(3, 1, 49, 16, 512, v, 188) and mp == 128
    for entries in P.SHAPE_TABLE.values():
        assert [e[0] for e in entries] == sorted(e[0] for e in entries)
        for _, var, sp, mp in entries:
            assert var in P.VARIANTS and sp >= 1 and mp >= 32
    rt2 = P.TreeRuntime(P.TreeConfig({P.ENV: "48", "G4_TREE_ATTN_SLIDING": "s_m128_n32_d256_dv128",
                                      "G4_TREE_SPLITS_SLIDING": "8"}))
    rt2.sms, rt2.shape_cfg = 188, {}
    assert rt2._shape("sliding", 1, 49, 2, 8, 256) == (P.VARIANTS["s_m128_n32_d256_dv128"], 8, 64)
    rt3 = P.TreeRuntime(P.TreeConfig({P.ENV: "48", "G4_TREE_MIN_SPLIT_TOKENS": "256"}))
    rt3.sms = 188
    assert rt3._shape("global", 1, 49, 16, 1, 512)[2] == 256
    with pytest.raises(ValueError):
        P.TreeRuntime(P.TreeConfig({P.ENV: "48", "G4_TREE_ATTN_GLOBAL": "s_m16_n32_d256"}))._shape(
            "global", 1, 49, 16, 1, 512)
    # flat workspace views (DIRECT when a launch would not fit)
    rt.ws = {"global": (torch.empty(2 * 17 * 784 * 512), torch.empty(2 * 17 * 784), torch.empty(2 * 17 * 784),
                        torch.zeros(2 * 49, dtype=torch.int32))}
    w = rt._workspace("global", 1, 49, 16, 1, 512, g, 16)
    assert w[0].shape == (1, 17, 784, 512) and w[1].shape == (1, 17, 784) and w[3].numel() == 98
    assert rt._workspace("global", 3, 49, 16, 1, 512, g, 16) is None
    assert rt._workspace("sliding", 1, 49, 2, 8, 256, s_, 4) is None


def test_draft_steps_refuses_side_chains_without_fused_decode():
    rt = P.TreeRuntime(P.TreeConfig({P.ENV: "45", "G4_TREE_SIDE": "2"}))
    rt.bound, rt.max_tree_reqs = True, 2
    temp = np.zeros(8, dtype=np.float32)
    ss = types.SimpleNamespace(temperature=types.SimpleNamespace(np=temp), num_logprobs=np.full(8, -1))
    spec = types.SimpleNamespace(supports_decode_metadata_update=False)
    runner = types.SimpleNamespace(speculator=spec, sampler=types.SimpleNamespace(
        sampling_states=ss, needs_logits_processing=np.zeros(8, bool)))
    b = types.SimpleNamespace(num_reqs=1, idx_mapping_np=np.array([0]), has_structured_output_reqs=False)
    assert rt.draft_steps(runner, b, 45) == 12 and not rt.propose_tree and rt.propose_fill == 45
    spec.supports_decode_metadata_update = True
    assert rt.draft_steps(runner, b, 45) == 45 and rt.propose_tree   # side mode: the budget picks the graphs


def test_side_decode_feeds_only_valid_token_ids_during_capture():
    """Capture / warmup run side_decode with dummy rows (up to 512, beyond the stats buffer) and stats ids that are
    still -1: every id written to the draft input must be a valid vocab id, and nothing may index past the
    stats buffer."""
    L, D = 3, 12
    par, _ = P.side_template(D, L)
    rt = P.TreeRuntime(P.TreeConfig({P.ENV: str(len(par)), "G4_TREE_SIDE": str(L)}))
    rt.bound, rt.max_tree_reqs, rt.vocab = True, 2, 1000
    rt.dstats = {"ids": torch.full((16, D, 8), -1, dtype=torch.int32)}

    class S(_FakeSpec):
        def _run_model(self, num_tokens, md, sm, ntad, mode):
            assert int(self.input_buffers.input_ids[:num_tokens].min()) >= 0
            return torch.zeros(num_tokens, 4), torch.zeros(num_tokens, 4)

        def sample_draft(self, hs, *a):
            pass  # stats untouched: still -1

    spec = S(rt)
    spec.input_buffers.input_ids = torch.zeros(600, dtype=torch.int32)
    spec.hidden_states = torch.zeros(600, 4)
    spec.idx_mapping = torch.zeros(600, dtype=torch.int64)
    spec.sample_src_positions = torch.zeros(600, dtype=torch.int64)
    spec.input_buffers.positions = torch.zeros(600, dtype=torch.int64)
    spec.input_buffers.query_start_loc = torch.arange(601, dtype=torch.int32)
    for rows in (1, 4, 8, 512):
        rt.side_decode(spec, rows, rows, None, None, None, None, len(par))
        assert int(spec.input_buffers.input_ids[:rows].min()) >= 0


def test_logprob_row_permutation_follows_the_accepted_path():
    """_logprobs gathers logits row cu + k = row cu + p_k for k <= a (the rest untouched); checked through the
    same scatter on a toy batch (vLLM's compute_topk_scores is not needed for the permutation)."""
    import inspect as _inspect
    src = _inspect.getsource(P.TreeRuntime._logprobs)
    assert "compute_topk_scores" in src and "_flatten_sampled_kernel" in src
    path = torch.tensor([[0, 2, 5, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=torch.int32)
    acc = torch.tensor([2, 1, 0], dtype=torch.int32)
    cu = torch.tensor([0, 7, 10, 11], dtype=torch.int32)
    n_logits, (R, W) = 11, path.shape
    k = torch.arange(W)
    start = cu[:R].long()[:, None]
    dst = start + k[None, :]
    ok = (k[None, :] <= acc.long()[:, None]) & (dst < cu[1:R + 1].long()[:, None])
    perm = torch.arange(n_logits + 1)
    perm.scatter_(0, torch.where(ok, dst, n_logits).reshape(-1), torch.where(ok, start + path.long(), n_logits)
                  .reshape(-1))
    assert perm[:n_logits].tolist() == [0, 2, 5, 3, 4, 5, 6, 7, 8, 9, 10]


@pytest.mark.parametrize("name,L,S,n1,n2", [("vllm-0.33.0-v2-lead-tree3-l4", 4, 1, 62, 45),
                                          ("vllm-0.33.0-v2-lead-tree3-s2l2", 2, 2, 64, 45)])
def test_tree3_configs_bigger_static_trees_per_batch_size(name, L, S, n1, n2):
    import json
    e, base = EngineConfig.load(name), EngineConfig.load("vllm-0.33.0-v2-lead-pfa4s")
    assert e.raw["image_patches"] == base.raw["image_patches"] + [P.NAME, PA.NAME, PD.NAME, PG.NAME, PT.NAME]
    env = dict(e.env)
    assert env.pop(P.ENV) == f"{n2},{n1}" and env.pop("G4_TREE_SIDE") == str(L) and env.pop("G4_TREE_SIBS") == str(S)
    assert env.pop("G4_TREE_DEPTH") == "12" and env == dict(base.env)
    sc = json.loads(next(a[1] for a in e.args if a[0] == "--speculative-config"))
    assert sc["num_speculative_tokens"] == n1
    assert sc["num_speculative_tokens_per_batch_size"][:3] == [[1, 1, n1], [2, 2, n2], [3, 4, 12]]
    cfg = P.TreeConfig(e.env)
    assert cfg.budgets == (n2, n1) and cfg.rows_per_req == 1 + S * L and n1 + 1 <= 65
    full = len(P.side_template(12, L, sibs=S)[0])
    assert n1 == min(full, 64)
    rt = P.TreeRuntime(cfg)
    for n in (n1, n2):  # truncated shapes stay valid trees, depth <= 12
        t = KT.Tree(list(range(n + 1)), rt.templates[n].parent.tolist())
        assert max(t.depth) <= 12 and t.n == n + 1


def test_side_rows_are_disjoint_per_pass():
    for L, S in ((2, 2), (4, 1), (3, 3)):
        B = 1 + S * L
        for j in range(1, 12):
            live = {}
            for d0 in range(1, 13):
                if d0 <= j <= d0 + L - 1:
                    for rho in range(1, S + 1):
                        b = P.side_row(d0, rho, L)
                        assert 1 <= b < B and b not in live
                        live[b] = (d0, rho)


# ------------------------------------------------------------------------------------------------ dynamic tree
class _FakeDynSpec(_FakeSpec):
    """Like _FakeSpec, plus rescored logits / rank-1 probability in the stats buffers (val, p1)."""

    def dist(self, path):
        r = random.Random(hash(("d",) + path) & 0xFFFFFF)
        toks = r.sample(range(100, 400), 8)
        logits = sorted((r.gauss(0, 2.5) for _ in range(8)), reverse=True)
        import math
        p1 = 1.0 / sum(math.exp(x - logits[0]) for x in logits)  # softmax over the 8 shown (stand-in for 32)
        return toks, logits, p1

    def root(self, R):
        for r in range(R):
            self.hidden_states[r, 0] = 0
            toks, logits, p1 = self.dist(())
            self._write(r, 0, toks, logits, p1)
            self.draft_tokens[r, 0] = toks[0]

    def _write(self, i, j, toks, logits, p1):
        st = self.rt.dstats
        st["ids"][i, j, :] = torch.tensor(toks, dtype=torch.int32)
        st["val"][i, j, :] = torch.tensor(logits)
        st["p1"][i, j] = p1

    def sample_draft(self, hs, ssp, idx, temp, seeds, step, logits):
        j = int(step)
        for i in range(hs.shape[0]):
            self._write(i, j, *self.dist(self.paths[int(hs[i, 0])]))


def _dyn_reference(spec, D, B, K, N):
    """Independent EAGLE-2 reference with the runtime's conventions: candidate index order, score = cumulative
    log-prob - 1e-5 * depth, frontier = top-B of the previous pass, tree = top-N by score sorted by (depth,
    candidate index)."""
    import math

    def lps(path):
        toks, logits, p1 = spec.dist(path)
        return [(t, x - logits[0] + math.log(p1)) for t, x in zip(toks[:K], logits[:K])]

    cands = []  # (tok, parent cand index or -1, score, depth, path)
    for t, lp in lps(()):
        cands.append((t, -1, lp - 1e-5, 1, (t,)))
    front = sorted(range(K), key=lambda c: (-cands[c][2], c))[:B]
    for step in range(1, D):
        new = []
        for c in front:
            for t, lp in lps(cands[c][4]):
                new.append(len(cands))
                cands.append((t, c, cands[c][2] + lp - 1e-5, step + 1, cands[c][4] + (t,)))
        front = sorted(new, key=lambda c: (-cands[c][2], c))[:B]
    top = sorted(range(len(cands)), key=lambda c: (-cands[c][2], c))[:N]
    top.sort(key=lambda c: (cands[c][3], c))
    pos = {c: i + 1 for i, c in enumerate(top)}
    return ([cands[c][0] for c in top], [pos.get(cands[c][1], 0) for c in top], [cands[c][3] for c in top])


@pytest.mark.parametrize("B,K,N,R", [(4, 4, 48, 1), (3, 5, 40, 2), (4, 2, 24, 2)])
def test_dynamic_tree_matches_eagle2_reference(B, K, N, R):
    D = 12
    env = {P.ENV: str(N), "G4_TREE_DYN": "1", "G4_TREE_BEAM": str(B), "G4_TREE_TOPK": str(K)}
    rt = P.TreeRuntime(P.TreeConfig(env))
    rt.bound, rt.propose_tree, rt.propose_n, rt.max_tree_reqs, rt.vocab = True, True, N, 2, 1000
    rt.dstats = {"ids": torch.full((64, D, 8), -1, dtype=torch.int32),
                 "val": torch.full((64, D, 8), float("-inf")), "p1": torch.full((64, D), float("nan"))}

    class Runner:
        max_num_reqs, max_num_tokens = 16, 256
    rt._bind_dyn(Runner(), torch.device("cpu"), 63)
    rt.slot_kind, rt.slot_n = np.zeros(16, dtype=np.int8), np.zeros(16, dtype=np.int32)
    spec = _FakeDynSpec(rt)
    spec.root(R)
    spec.idx_mapping[:R] = torch.tensor([3 + r for r in range(R)])
    batch = types.SimpleNamespace(seq_lens_cpu_upper_bound=torch.tensor([9] * R, dtype=torch.int32),
                                  idx_mapping=torch.tensor([3 + r for r in range(R)]),
                                  idx_mapping_np=np.array([3 + r for r in range(R)]), num_reqs=R)
    rows = rt.side_expand(spec, batch, R, N)
    assert rows == R * B
    rt.side_decode(spec, rows, rows, None, None, None, None, N)
    assert rt.side_restore(spec, rows) == R
    rt.proposed(None, batch, spec.draft_tokens[:R], N)
    ref_tok, ref_par, ref_dep = _dyn_reference(spec, D, B, K, N)
    for r in range(R):
        assert spec.draft_tokens[r, :N].tolist() == ref_tok
        assert rt.sel_par[r, 1:N + 1].tolist() == ref_par and rt.sel_dep[r, 1:N + 1].tolist() == ref_dep
        slot = 3 + r
        par = rt.par_s[slot, :N + 1].tolist()
        t = KT.Tree([0] + ref_tok, par)                 # valid: topological, distinct siblings
        assert rt.dep_s[slot, :N + 1].tolist() == t.depth
        assert [list(x) for x in rt.anc_s[slot, :N + 1].tolist()] == KT.ancestor_mask_words(t)
        assert rt.slot_kind[slot] == 2 and rt.slot_n[slot] == N


def test_dynamic_inputs_gather_rows_from_slots():
    N, D = 24, 12
    rt = P.TreeRuntime(P.TreeConfig({P.ENV: str(N), "G4_TREE_DYN": "1"}))
    rt.bound, rt.max_tree_reqs = True, 2

    class Runner:
        max_num_reqs, max_num_tokens = 8, 256
    rt._bind_dyn(Runner(), torch.device("cpu"), 30)
    mt = 256
    rt.depth_b = torch.zeros(mt, dtype=torch.int32)
    rt.parent_b = torch.full((mt,), -1, dtype=torch.int32)
    rt.anc_b = torch.zeros((mt, 4), dtype=torch.int32)
    rt.slot_kind = np.zeros(8, dtype=np.int8)
    rt.slot_n = np.zeros(8, dtype=np.int32)
    rnd = random.Random(1)
    t = KT.synthetic_tree(N + 1, depth=8, seed=rnd.randrange(100))
    words = KT.ancestor_mask_words(t)
    rt.par_s[5, :N + 1] = torch.tensor(t.parent, dtype=torch.int32)
    rt.dep_s[5, :N + 1] = torch.tensor(t.depth, dtype=torch.int32)
    rt.anc_s[5, :N + 1] = torch.tensor(words, dtype=torch.int32)
    rt.slot_kind[5], rt.slot_n[5] = 2, N
    runner = types.SimpleNamespace(input_buffers=_Buf(128))
    pos0 = runner.input_buffers.positions.clone()
    rt.inputs(runner, _batch([N, 12], [5, 2], extra_q=[7]))     # dynamic tree + a chain-drafted request + prefill
    st = rt.step
    assert st.sample_tree and st.n_tree == 2 and not st.pure and st.max_nodes == N + 1
    assert rt.depth_b[:N + 1].tolist() == t.depth and rt.parent_b[:N + 1].tolist() == t.parent
    assert rt.depth_b[N + 1:N + 14].tolist() == list(range(13))
    assert rt.parent_b[N + 1:N + 14].tolist() == [-1] + list(range(12))
    shift = torch.arange(N + 1) - torch.tensor(t.depth)
    assert torch.equal(runner.input_buffers.positions[:N + 1], pos0[:N + 1] - shift)
    assert torch.equal(runner.input_buffers.positions[N + 1:], pos0[N + 1:])
    assert rt.max_path == 13


def test_dynamic_config_and_graph_ks(monkeypatch):
    c = P.TreeConfig({P.ENV: "48,32", "G4_TREE_DYN": "1", "G4_TREE_BEAM": "4", "G4_TREE_TOPK": "4"})
    assert c.dyn and c.rows_per_req == 4 and c.cands == 4 + 11 * 16 and c.k == {32: 4, 48: 4}
    for bad in ({"G4_TREE_SIDE": "2"}, {"G4_TREE_TOPK": "9"}, {"G4_TREE_BEAM": "0"}):
        with pytest.raises(ValueError):
            P.TreeConfig({P.ENV: "48", "G4_TREE_DYN": "1", **bad})
    with pytest.raises(ValueError):
        P.TreeConfig({P.ENV: "200", "G4_TREE_DYN": "1"})
    out, _ = PG.patch_text(GRAPHS_EXCERPT)
    ns = {"BatchExecutionDescriptor": object}
    exec(compile(out, "graphs", "exec"), ns)
    monkeypatch.setenv("G4_TREE_BUDGETS", "48")
    monkeypatch.setenv("G4_TREE_DYN", "1")
    assert ns["_g4_tree_draft_ks"]([0, 48, 12]) == {0, 48, 12}
    assert ns["_g4_tree_draft_ks"]([0, 64, 45, 25, 8]) == {0, 64, 45, 25, 8, 12}   # tree5-c4n25: D added


@pytest.mark.parametrize("name,n1,n2", [("vllm-0.33.0-v2-lead-tree4-dyn", 54, 40),
                                       ("vllm-0.33.0-v2-lead-tree4-dyn-n64", 64, 45)])
def test_tree4_dynamic_configs(name, n1, n2):
    import json
    e, base = EngineConfig.load(name), EngineConfig.load("vllm-0.33.0-v2-lead-pfa4s")
    assert e.raw["image_patches"] == base.raw["image_patches"] + [P.NAME, PA.NAME, PD.NAME, PG.NAME, PT.NAME]
    env = dict(e.env)
    assert env.pop(P.ENV) == f"{n2},{n1}" and env.pop("G4_TREE_DYN") == "1" and env.pop("G4_TREE_BEAM") == "4"
    assert env.pop("G4_TREE_TOPK") == "4" and env.pop("G4_TREE_DEPTH") == "12" and env == dict(base.env)
    sc = json.loads(next(a[1] for a in e.args if a[0] == "--speculative-config"))
    assert sc["num_speculative_tokens"] == n1
    assert sc["num_speculative_tokens_per_batch_size"][:3] == [[1, 1, n1], [2, 2, n2], [3, 4, 12]]
    cfg = P.TreeConfig(e.env)
    assert cfg.dyn and cfg.budgets == (n2, n1) and cfg.rows_per_req == 4


def test_draft_rows_route_through_tree_kernel_only_inside_multi_row_loops(monkeypatch):
    rt = P.TreeRuntime(P.TreeConfig({P.ENV: "54", "G4_TREE_SIDE": "3", "G4_TREE_DRAFT_ATTN": "1"}))
    rt.bound, rt.max_tree_reqs, rt.sms, rt.shape_cfg = True, 2, 188, {}
    draft = types.SimpleNamespace(kv_sharing_target_layer_name="model.layers.5.self_attn.attn")
    md = types.SimpleNamespace(max_query_len=1, seq_lens=torch.tensor([41, 41, 41, 41, 77, 77, 77, 77],
                                                                        dtype=torch.int32),
                               block_table=torch.arange(8 * 3, dtype=torch.int32).view(8, 3))
    assert rt.attn_plan(None, draft, md) is None                 # outside a multi-row loop: vLLM kernel
    rt.draft_group = 4
    plan = rt.attn_plan(None, draft, md)
    assert isinstance(plan, P.DraftPlan) and plan.pure and plan.rows == 4
    rt.cfg.draft_attn = False
    assert rt.attn_plan(None, draft, md) is None                 # switch off: vLLM kernel
    rt.cfg.draft_attn = True
    rt.draft_cu = {1: torch.tensor([0, 4], dtype=torch.int32), 2: torch.tensor([0, 4, 8], dtype=torch.int32)}
    rt.draft_depth = torch.full((8,), -1, dtype=torch.int32)
    rt.draft_anc = torch.zeros((8, 4), dtype=torch.int32)
    seen = {}

    def fake(q, kc, vc, bt, seq, cu, depth, anc, out, scale, window, max_nodes, sp, var, ws, min_split, has_tree):
        seen.update(bt=bt.clone(), seq=seq.clone(), cu=cu, window=window, max_nodes=max_nodes, has_tree=has_tree,
                    sp=sp)
    monkeypatch.setattr(P, "tree_verify_attention", fake)
    impl = types.SimpleNamespace(sliding_window=(1023, 0), scale=1.0)
    q = torch.zeros(8, 16, 256)
    kc = torch.zeros(10, 16, 8, 256)
    rt.attn_run(plan, impl, q, kc, kc, torch.zeros(8, 16, 256), md)
    assert seen["bt"].tolist() == [[0, 1, 2], [12, 13, 14]]        # one block-table row per request
    assert seen["seq"].tolist() == [45, 81]                      # p + 1 + B: kernel context = [0, p]
    assert seen["cu"].tolist() == [0, 4, 8] and seen["max_nodes"] == 4 and seen["has_tree"] is False
    assert seen["window"] == 1024 and seen["sp"] == 1             # no workspace in this test -> DIRECT


@pytest.mark.parametrize("name,base_name", [("vllm-0.33.0-v2-lead-tree2-dattn", "vllm-0.33.0-v2-lead-tree2"),
                                            ("vllm-0.33.0-v2-lead-tree4-dyn-dattn", "vllm-0.33.0-v2-lead-tree4-dyn")])
def test_draft_attention_configs(name, base_name):
    e, base = EngineConfig.load(name), EngineConfig.load(base_name)
    env = dict(e.env)
    assert env.pop("G4_TREE_DRAFT_ATTN") == "1" and env == dict(base.env)
    assert e.args == base.args and e.raw["image_patches"] == base.raw["image_patches"]
    assert P.TreeConfig(e.env).draft_attn


def test_context_gating_tells_the_scheduler_a_chain_or_a_tree_prefix():
    env = {P.ENV: "54", "G4_TREE_SIDE": "3", "G4_TREE_MAX_CTX": "3072", "G4_TREE_MID_CTX": "2048",
           "G4_TREE_MID_BUDGET": "25"}
    rt = P.TreeRuntime(P.TreeConfig(env))
    rt.bound, rt.max_tree_reqs = True, 2
    rt.slot_kind, rt.slot_n = np.zeros(8, dtype=np.int8), np.zeros(8, dtype=np.int32)
    temp = np.zeros(8, dtype=np.float32)
    ss = types.SimpleNamespace(temperature=types.SimpleNamespace(np=temp), num_logprobs=np.full(8, -1))
    runner = types.SimpleNamespace(speculator=types.SimpleNamespace(supports_decode_metadata_update=True),
                                   sampler=types.SimpleNamespace(sampling_states=ss,
                                                                 needs_logits_processing=np.zeros(8, bool)))

    def batch(*ctx):
        return types.SimpleNamespace(num_reqs=len(ctx), idx_mapping_np=np.arange(len(ctx)),
                                     has_structured_output_reqs=False,
                                     seq_lens_cpu_upper_bound=torch.tensor(ctx, dtype=torch.int32))
    assert rt.draft_steps(runner, batch(1100), 54) == 54 and rt.propose_tree
    assert rt.handler_count(runner, 54) is None                     # short context: the full tree
    assert rt.draft_steps(runner, batch(1100, 2500), 54) == 54 and rt.propose_tree
    assert rt.handler_count(runner, 54) == 25                       # mid context: a 25-draft prefix
    assert rt.draft_steps(runner, batch(900, 8300), 54) == 12 and not rt.propose_tree
    assert rt.handler_count(runner, 54) == 12 and rt.ctx_fallbacks == 1   # long context: plain chain next step
    assert rt.draft_steps(runner, batch(8300), 12) is None and rt.handler_count(runner, 12) is None  # chain budgets
    assert rt.handler_count(runner, 0) is None
    tm = rt.templates[54]
    pre = KT.Tree(list(range(26)), tm.parent[:26].tolist())        # the prefix is itself a valid tree
    assert pre.n == 26
    for leaf_or_dyn in ({P.ENV: "48"}, {P.ENV: "48", "G4_TREE_DYN": "1"}):
        assert P.TreeConfig(leaf_or_dyn).max_ctx == 3072 and P.TreeConfig(leaf_or_dyn).mid_ctx == 0
    with pytest.raises(ValueError):
        P.TreeConfig({P.ENV: "54", "G4_TREE_SIDE": "3", "G4_TREE_MID_CTX": "4000", "G4_TREE_MID_BUDGET": "25"})
    with pytest.raises(ValueError):
        P.TreeConfig({P.ENV: "54", "G4_TREE_SIDE": "3", "G4_TREE_MID_CTX": "2000", "G4_TREE_MID_BUDGET": "8"})


class Gemma4Speculator:  # bind() checks the speculator class name
    def __init__(self, D):
        self.current_draft_step = torch.zeros((), dtype=torch.int64)
        self.supports_decode_metadata_update = True
        self.draft_attn_layer_names = set()

        class Head:
            V = 1000
            stats = None

            def enable_stats(hd, step, rows, depth, topn):
                hd.stats = {"step": step, "rows": rows, "depth": depth, "topn": topn,
                            "ids": torch.full((rows, depth, topn), -1, dtype=torch.int32),
                            "val": torch.full((rows, depth, topn), float("-inf")),
                            "p1": torch.full((rows, depth), float("nan"))}
                return hd.stats
        self.model = types.SimpleNamespace(_g4_dhq=Head())


@pytest.mark.parametrize("env", [
    {P.ENV: "48"},                                                                  # leaf
    {P.ENV: "24,48"},                                                               # leaf, two budgets
    {P.ENV: "54", "G4_TREE_SIDE": "3"},                                             # side
    {P.ENV: "45,64", "G4_TREE_SIDE": "2", "G4_TREE_SIBS": "2"},                     # side, siblings
    {P.ENV: "54", "G4_TREE_SIDE": "3", "G4_TREE_DRAFT_ATTN": "1"},                  # side + draft attention
    {P.ENV: "40,54", "G4_TREE_DYN": "1"},                                           # dynamic
    {P.ENV: "45,64", "G4_TREE_DYN": "1", "G4_TREE_DRAFT_ATTN": "1"},                # dynamic + draft attention
    {P.ENV: "54", "G4_TREE_SIDE": "3", "G4_TREE_MID_CTX": "2048", "G4_TREE_MID_BUDGET": "25",
     "G4_TREE_SPLITS_GLOBAL": "auto", "G4_TREE_ATTN_SLIDING": "s_m64_n32_d256"},    # gating + overrides
])
def test_bind_runs_for_every_mode_on_a_fake_runner(env, monkeypatch):
    monkeypatch.setenv("G4_DRAFT_PREFILL_LAST", "1")
    budgets = sorted(int(x) for x in env[P.ENV].split(","))
    table = ([[1, 1, budgets[-1]], [2, 2, budgets[0]]] if len(budgets) > 1 else [[1, 2, budgets[0]]])
    table += [[3, 4, 12], [5, 4096, 4]]
    runner = types.SimpleNamespace(
        speculator=Gemma4Speculator(12), device=torch.device("cpu"), num_speculative_steps=budgets[-1],
        max_num_reqs=16, max_num_tokens=512, vocab_size=1000,
        vllm_config=types.SimpleNamespace(speculative_config=types.SimpleNamespace(
            num_speculative_tokens_per_batch_size=table)),
        compilation_config=types.SimpleNamespace(static_forward_context={}))
    import logging

    class Fmt(logging.Handler):  # format every record, as vLLM's handlers do (a bad %-arg raises there)
        def emit(self, record):
            record.getMessage()
    h = Fmt()
    h.handleError = lambda record: (_ for _ in ()).throw(RuntimeError("log formatting failed"))
    P.logger.addHandler(h)
    old_level = P.logger.level
    P.logger.setLevel(logging.INFO)
    try:
        rt = P.TreeRuntime(P.TreeConfig(env))
        rt.hook("bind", runner)
    finally:
        P.logger.removeHandler(h)
        P.logger.setLevel(old_level)
    assert rt.bound and rt.max_tree_reqs == 2 and rt.depth_b.numel() == 512
    assert rt.dstats["depth"] == 12 and rt.vocab == 1000
    if rt.cfg.dyn:
        assert rt.par_s.shape == (17, budgets[-1] + 1) and rt.sel_tok.shape == (2, budgets[-1])
    if rt.rows_mode and rt.cfg.draft_attn:
        assert rt.draft_cu[2].tolist() == [0, rt.cfg.rows_per_req, 2 * rt.cfg.rows_per_req]
    for kind in ("global", "sliding"):  # every launch shape a step can bake resolves
        kvh, hd, hq = rt.shapes[kind]
        for r in (1, 2):
            for n in range(2, budgets[-1] + 2):
                var, sp, mp = rt._shape(kind, r, n, hq // kvh, kvh, hd)
                assert sp >= 1 and mp >= 1


@pytest.mark.parametrize("name,n3,long_ctx", [("vllm-0.33.0-v2-lead-tree5-c4n25", 25, False),
                                             ("vllm-0.33.0-v2-lead-tree5-c4n32", 32, False),
                                             ("vllm-0.33.0-v2-lead-tree5-long", 25, True)])
def test_tree5_configs(name, n3, long_ctx):
    import json
    e, base = EngineConfig.load(name), EngineConfig.load("vllm-0.33.0-v2-lead-tree4-dyn-n64")
    env = dict(e.env)
    assert env.pop(P.ENV) == f"{n3},45,64"
    if long_ctx:
        assert env.pop("G4_TREE_MAX_CTX") == "1048576" and env.pop("G4_TREE_MID_CTX") == "3072"
        assert env.pop("G4_TREE_MID_BUDGET") == str(n3)
    base_env = dict(base.env)
    base_env.pop(P.ENV)
    assert env == base_env and e.raw["image_patches"] == base.raw["image_patches"]
    sc = json.loads(next(a[1] for a in e.args if a[0] == "--speculative-config"))
    assert sc["num_speculative_tokens"] == 64
    assert sc["num_speculative_tokens_per_batch_size"][:4] == [[1, 1, 64], [2, 2, 45], [3, 4, n3], [5, 15, 8]]
    cfg = P.TreeConfig(e.env)
    assert cfg.dyn and cfg.budgets == (n3, 45, 64) and cfg.rows_per_req == 4
    if long_ctx:
        assert cfg.mid_budget in cfg.budgets and cfg.max_ctx > 100000


def test_mid_context_proposes_the_mid_budget_tree_when_it_is_a_budget():
    env = {P.ENV: "25,45,64", "G4_TREE_DYN": "1", "G4_TREE_MAX_CTX": "1048576", "G4_TREE_MID_CTX": "3072",
           "G4_TREE_MID_BUDGET": "25"}
    rt = P.TreeRuntime(P.TreeConfig(env))
    rt.bound, rt.max_tree_reqs = True, 4
    temp = np.zeros(8, dtype=np.float32)
    ss = types.SimpleNamespace(temperature=types.SimpleNamespace(np=temp), num_logprobs=np.full(8, -1))
    runner = types.SimpleNamespace(speculator=types.SimpleNamespace(supports_decode_metadata_update=True),
                                   sampler=types.SimpleNamespace(sampling_states=ss,
                                                                 needs_logits_processing=np.zeros(8, bool)))
    b = types.SimpleNamespace(num_reqs=1, idx_mapping_np=np.arange(1), has_structured_output_reqs=False,
                              seq_lens_cpu_upper_bound=torch.tensor([8300], dtype=torch.int32))
    assert rt.draft_steps(runner, b, 64) == 25 and rt.propose_n == 25 and rt.handler_count(runner, 64) == 25
    b.seq_lens_cpu_upper_bound = torch.tensor([1100], dtype=torch.int32)
    assert rt.draft_steps(runner, b, 64) == 64 and rt.propose_n == 64 and rt.handler_count(runner, 64) is None
    b4 = types.SimpleNamespace(num_reqs=4, idx_mapping_np=np.arange(4), has_structured_output_reqs=False,
                               seq_lens_cpu_upper_bound=torch.tensor([1100] * 4, dtype=torch.int32))
    assert rt.draft_steps(runner, b4, 25) == 25 and rt.propose_tree          # c = 4 tree (cap 4)
    # mid budget that is not a budget: prefix of the full tree, proposed at the full size
    rt2 = P.TreeRuntime(P.TreeConfig({**env, P.ENV: "45,64", "G4_TREE_MID_BUDGET": "30"}))
    rt2.bound, rt2.max_tree_reqs = True, 2
    b.seq_lens_cpu_upper_bound = torch.tensor([8300], dtype=torch.int32)
    assert rt2.draft_steps(runner, b, 64) == 64 and rt2.handler_count(runner, 64) == 30


TARGET_GRAPHS_EXCERPT = '''from typing import NamedTuple


class AttentionState(NamedTuple):
    x: int


class M:
    def lens(self, dense_schedule, num_new_sampled_tokens_per_step=1):
        if True:
            decode_query_lens = sorted(
                {
                    num_spec + num_new_sampled_tokens_per_step
                    for num_spec in dense_schedule[1:]
                }
            )
        return decode_query_lens
'''


def test_target_graphs_capture_the_chain_fallback_q_len(monkeypatch):
    out, changed = PT.patch_text(TARGET_GRAPHS_EXCERPT)
    assert changed and PT.patch_text(out) == (out, False)
    ns = {}
    exec(compile(out, "cgu", "exec"), ns)
    sched = [0, 64, 45, 25, 25, 8, 8]                   # tree5-c4n25: no 12 in the table
    monkeypatch.delenv("G4_TREE_BUDGETS", raising=False)
    assert ns["M"]().lens(sched) == [9, 26, 46, 65]     # upstream
    monkeypatch.setenv("G4_TREE_BUDGETS", "25,45,64")
    monkeypatch.delenv("G4_TREE_DEPTH", raising=False)
    assert ns["M"]().lens(sched) == [9, 13, 26, 46, 65]  # + the D-chain verify q_len
    assert PT.NAME in A.KNOWN and PT.NAME in VLLM_PATCHES_EXP and A.load_patch(PT.NAME).RELPATH == PT.RELPATH


# ------------------------------------------------------------------------------------- tva (packed-head split-K)
TVA_BEGIN, TVA_END = "# --- tva kernel begin", "# --- tva kernel end ---"


def _tva_block(path):
    text = pathlib.Path(path).read_text(encoding="utf-8")
    assert text.count(TVA_BEGIN) == 1 and text.count(TVA_END) == 1, path
    return text[text.index(TVA_BEGIN):text.index(TVA_END)]


def test_tva_kernel_is_a_verbatim_copy_of_the_lab_kernel():
    assert _tva_block(PATCH_DIR / "tree_spec.py") == _tva_block(KDIR / "tree_ctx_attn.py")


def _lab_tva_variants():
    tree = ast.parse((KDIR / "tree_ctx_attn.py").read_text(encoding="utf-8"))
    return {c.args[0].value: tuple(ast.literal_eval(a) for a in c.args[1:]) for c in ast.walk(tree)
            if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "_v" and c.args
            and isinstance(c.args[0], ast.Constant)}


def test_tva_variants_and_launch_meta_match_the_lab():
    lab = _lab_tva_variants()
    assert lab and lab == P.TVA_VARIANTS
    TA = _load_kernel_mod("tree_ctx_attn_lab", "tree_ctx_attn.py")
    for name, var in P.TVA_VARIANTS.items():
        v = {**TA.GLOBAL_VARIANTS, **TA.SLIDING_VARIANTS}[name]
        for d in (256, 512):
            assert P.tva_launch_meta(var, d) == TA.launch_meta(v, d), (name, d)
    for table, hd, grp in ((TA.GLOBAL_VARIANTS, 512, 16), (TA.SLIDING_VARIANTS, 256, 2)):
        for name, v in table.items():
            assert TA.fit_error(v, hd, grp) is None, name


def test_tva_launch_passes_exactly_the_kernel_parameters():
    tree = ast.parse((PATCH_DIR / "tree_spec.py").read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_g4_tva_fwd")
    params = [a.arg for a in fn.args.args]
    meta = set(P.tva_launch_meta(P.TVA_VARIANTS["t_m64_n64_c64_w4x2_s3"], 512)) - {"num_warps"}
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Subscript)
             and getattr(n.func.value, "id", "") == "_g4_tva_fwd"]
    assert len(calls) == 1
    c = calls[0]
    kw = [k.arg for k in c.keywords if k.arg is not None]
    assert len(c.args) + len(kw) + len(meta) == len(params)
    assert set(params[len(c.args):]) == set(kw) | meta


def test_tva_config_parsing():
    c = P.TreeConfig({P.ENV: "25,45,64", "G4_TREE_DYN": "1"})
    assert not c.tva and not c.tva_chain
    c = P.TreeConfig({P.ENV: "25,45,64", "G4_TREE_DYN": "1", "G4_TREE_TVA": "1", "G4_TVA_CHAIN": "global",
                      "G4_TVA_CHAIN_MIN_REQS": "2", "G4_TVA_SPLITS_SLIDING": "3",
                      "G4_TVA_VARIANT_GLOBAL": "t_m32_n64_c64_w2x2_s4"})
    assert c.tva == {"global", "sliding"} and c.tva_chain == {"global"} and c.tva_chain_min_reqs == 2
    assert c.tva_splits == {"global": 0, "sliding": 3} and c.tva_variant["global"] == "t_m32_n64_c64_w2x2_s4"
    for bad in ({"G4_TREE_TVA": "local"}, {"G4_TVA_VARIANT_SLIDING": "nope"}, {"G4_TVA_CHAIN_MAX_Q": "1"},
                {"G4_TVA_CHAIN_MIN_REQS": "0"}):
        with pytest.raises(ValueError):
            P.TreeConfig({P.ENV: "25", "G4_TREE_DYN": "1", **bad})


def test_tva_shapes_overrides_and_workspace_views():
    rt = P.TreeRuntime(P.TreeConfig({P.ENV: "64", "G4_TREE_DYN": "1", "G4_TREE_TVA": "1"}))
    rt.sms = 188
    assert rt._tva_shape("global", "tree", 1, 65, 16, 1) == (P.TVA_VARIANTS["t_m32_n64_c64_w2x2_s4"], 5)
    assert rt._tva_shape("global", "chain", 16, 11, 16, 1) == (P.TVA_VARIANTS["t_m64_n64_c64_w4x2_s3"], 3)
    assert rt._tva_shape("sliding", "tree", 1, 26, 2, 8) == (P.TVA_VARIANTS["t_m16_n64_c64_w1x4_s8"], 4)
    var, sp = rt._tva_shape("sliding", "chain", 16, 11, 2, 8)
    assert var in P.TVA_VARIANTS.values() and 1 <= sp <= P.TVA_MAX_SPLITS
    for kind, grp, kvh in (("global", 16, 1), ("sliding", 2, 8)):
        for mode in ("tree", "chain"):
            for r in (1, 2, 4, 16, 64):
                for n in (2, 11, 65):
                    name, s_ = P.tva_default(kind, mode, r, n, grp, kvh, 188)
                    assert name in P.TVA_VARIANTS and 1 <= s_ <= P.TVA_MAX_SPLITS
    rt2 = P.TreeRuntime(P.TreeConfig({P.ENV: "64", "G4_TREE_DYN": "1", "G4_TREE_TVA": "global",
                                      "G4_TVA_SPLITS_GLOBAL": "5", "G4_TVA_VARIANT_GLOBAL": "t_m32_n64_c64_w2x2_s4"}))
    rt2.sms = 188
    assert rt2._tva_shape("global", "tree", 1, 65, 16, 1) == (P.TVA_VARIANTS["t_m32_n64_c64_w2x2_s4"], 5)
    g = P.TVA_VARIANTS["t_m64_n64_c64_w4x2_s3"]
    rt.tva_ws = {"global": (torch.empty(11 * 1088 * 512), torch.empty(11 * 1088), torch.empty(11 * 1088),
                            torch.zeros(17, dtype=torch.int32))}
    w = rt._tva_workspace("global", 1, 65, 16, 1, 512, g, 11)
    assert w[0].shape == (1, 11, 1088, 512) and w[1].shape == (1, 11, 1088) and w[3].numel() == 17
    assert rt._tva_workspace("global", 2, 65, 16, 1, 512, g, 11) is None
    assert rt._tva_workspace("sliding", 1, 65, 2, 8, 256, g, 2) is None


def test_tva_chain_plan_routing():
    rt = P.TreeRuntime(P.TreeConfig({P.ENV: "25,45,64", "G4_TREE_DYN": "1", "G4_TVA_CHAIN": "global"}))
    glob = types.SimpleNamespace(sliding_window=None)
    slid = types.SimpleNamespace(sliding_window=(1023, 0))
    target = types.SimpleNamespace()
    md = lambda mq, r: types.SimpleNamespace(max_query_len=mq, seq_lens=torch.zeros(r))  # noqa: E731
    rt.step = P.NOT_TREE
    p = rt.attn_plan(glob, target, md(11, 16))
    assert isinstance(p, P.ChainPlan) and p.pure and p.max_q == 11
    assert rt.attn_plan(slid, target, md(11, 16)) is None            # kind not listed
    assert rt.attn_plan(glob, target, md(13, 3)) is None             # below min requests (default 4)
    assert isinstance(rt.attn_plan(glob, target, md(13, 4)), P.ChainPlan)
    assert rt.attn_plan(glob, target, md(17, 16)) is None            # q_len above the cap (prefill chunk)
    assert rt.attn_plan(glob, target, md(1, 16)) is None             # plain decode
    rt.step = None                                                   # capture: tree budgets win, else chain
    assert isinstance(rt.attn_plan(glob, target, md(26, 4)), P.TreeStep)
    assert isinstance(rt.attn_plan(glob, target, md(11, 16)), P.ChainPlan)
    assert rt.attn_plan(glob, types.SimpleNamespace(kv_sharing_target_layer_name="x"), md(11, 16)) is None


@pytest.mark.parametrize("suffix,extra", [
    ("tvc", {"G4_TVA_CHAIN": "global,sliding"}),
    ("tva", {"G4_TVA_CHAIN": "global,sliding", "G4_TREE_TVA": "1", "G4_TREE_MAX_CTX": "1048576"})])
def test_tva_configs_change_only_the_tva_switches(suffix, extra):
    lead = "vllm-0.33.0-v2-lead-tree5-c4n25-aw30s-b8704-pc2l16-rk4k"
    e, base = EngineConfig.load(f"{lead}-{suffix}"), EngineConfig.load(lead)
    assert dict(e.env) == {**dict(base.env), **extra}
    assert e.args == base.args and e.raw["image_patches"] == base.raw["image_patches"]
    cfg = P.TreeConfig(e.env)
    assert cfg.tva_chain == {"global", "sliding"} and cfg.tva_chain_min_reqs == 4
    assert cfg.tva == (frozenset(("global", "sliding")) if suffix == "tva" else frozenset())
