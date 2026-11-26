"""prefill_attn_g4 with G4_PFA_REST_TVA (mixed-step rest on the tva kernel): the patch text is unchanged and still
stacks with tree_attn, the empty-Rest return skips unified_attention in the patched forward, the fallback rules,
the variant fit, the own workspace, registration and the -rt engine config. CPU only (the kernel path itself is
checked on the GPU by kernels/pfa_rest_tva_check.py)."""

import sys
import types

import pytest

import test_patch_prefill_attn_g4 as T
from g4bench.config import EngineConfig
from g4bench.metadata import ENV_ALLOWLIST
from g4bench.patches import prefill_attn_g4 as P
from g4bench.patches import tree_attn as TA
from g4bench.patches import tree_spec as TS

LEAD = "vllm-0.33.0-v2-lead-tree5-c4n25-b8704-pc2l16-tva-fmlp-sm-dkv8a-lmhq-ta6av7-llt-sk32-dfa"


# --- patch text --------------------------------------------------------------------------------------------------


def test_registered_and_env_allowlisted():
    assert P.ENV_REST_TVA == "G4_PFA_REST_TVA"
    for k in (P.ENV_REST_TVA, P.ENV_REST_TVA_MIN_REQS, P.ENV_REST_TVA_MAX_Q):
        assert k in ENV_ALLOWLIST
    assert P.TREE_RUNTIME_NAME == TS.RUNTIME_NAME
    assert P.TREE_RUNTIME_PATH == TS.RUNTIME_PATH


def test_text_patch_unchanged_idempotent_and_stacks_with_tree_attn():
    out, changed = P.patch_text(T.EXCERPT)
    assert changed and P.patch_text(out) == (out, False)
    assert out == T.PATCHED and out.count(P.MARKER) == 4
    compile(out, "triton_attn.py", "exec")
    # the empty-Rest early return the runtime relies on is in the forward text, and tree_attn still anchors on it
    assert "                if g4_rest.num_reqs == 0:\n                    return output\n" in out
    stacked, changed = TA.patch_text(out)
    assert changed and TA.patch_text(stacked) == (stacked, False)
    compile(stacked, "triton_attn.py", "exec")
    assert P.NO_REST.num_reqs == 0 and P.NO_REST.num_tokens == 0


def test_flag_read_once_from_env(monkeypatch):
    import importlib.util

    for val, want in (("1", True), ("", False), ("0", False)):
        monkeypatch.setenv(P.ENV_REST_TVA, val)
        monkeypatch.setenv(P.ENV_REST_TVA_MAX_Q, "11")
        spec = importlib.util.spec_from_file_location("x_pfa_rest", P.RUNTIME_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.REST_TVA is want and mod.REST_TVA_MAX_Q == 11 and mod.REST_TVA_MIN_REQS == 4


# --- patched forward: the rest handled by the hook skips unified_attention ------------------------------------------


def _fake_tva(record):
    def run_rest_tva(impl, query, key_cache, value_cache, output, md, rest, window):
        record.append((rest, window))
        P.paged_attention_torch(query, key_cache, value_cache, output, md.block_table, md.query_start_loc,
                                md.seq_lens, range(rest.num_reqs), impl.scale, window)
        return True
    return run_rest_tva


@pytest.mark.parametrize("shape", [T.GLOBAL, T.SLIDING], ids=["global", "sliding"])
def test_rest_on_hook_skips_unified_attention(monkeypatch, shape):
    torch = T._torch()
    monkeypatch.setenv(P.ENV, "1")
    monkeypatch.setattr(P, "REST_TVA", True)
    rec = []
    monkeypatch.setattr(P, "run_rest_tva", _fake_tva(rec))
    cm, query, kc, vc = T._batch(shape, T.MIXED)
    calls = []
    md, out = T._run(T._load(T.PATCHED, calls), shape, cm, query, kc, vc)
    assert calls == []  # unified_attention never ran: prefill rows from the packed path, rest rows from the hook
    assert rec == [(P.Rest(3, 15, 7), shape["window"])]
    n = cm.num_actual_tokens
    torch.testing.assert_close(out[:n], T._expected(shape, cm, query, kc, vc)[:n], rtol=1e-5, atol=1e-5)
    assert torch.isnan(out[n:]).all()


def test_rest_hook_declining_keeps_unified_attention(monkeypatch):
    torch = T._torch()
    monkeypatch.setenv(P.ENV, "1")
    monkeypatch.setattr(P, "REST_TVA", True)
    monkeypatch.setattr(P, "run_rest_tva", lambda *a: False)
    cm, query, kc, vc = T._batch(T.GLOBAL, T.MIXED)
    calls = []
    _, out = T._run(T._load(T.PATCHED, calls), T.GLOBAL, cm, query, kc, vc)
    assert calls == [dict(num_seqs=3, tokens=15, max_q=7)]
    n = cm.num_actual_tokens
    torch.testing.assert_close(out[:n], T._expected(T.GLOBAL, cm, query, kc, vc)[:n], rtol=1e-5, atol=1e-5)


def test_flag_off_never_calls_the_hook(monkeypatch):
    monkeypatch.setenv(P.ENV, "1")
    monkeypatch.setattr(P, "REST_TVA", False)

    def boom(*a):
        raise AssertionError("run_rest_tva called with the flag off")
    monkeypatch.setattr(P, "run_rest_tva", boom)
    cm, query, kc, vc = T._batch(T.GLOBAL, T.MIXED)
    calls = []
    T._run(T._load(T.PATCHED, calls), T.GLOBAL, cm, query, kc, vc)
    assert calls == [dict(num_seqs=3, tokens=15, max_q=7)]


def test_prefill_only_batch_never_calls_the_hook(monkeypatch):
    monkeypatch.setenv(P.ENV, "1")
    monkeypatch.setattr(P, "REST_TVA", True)
    rec = []
    monkeypatch.setattr(P, "run_rest_tva", _fake_tva(rec))
    cm, query, kc, vc = T._batch(T.GLOBAL, [(0, 20), (33, 64)], seed=1)
    calls = []
    T._run(T._load(T.PATCHED, calls), T.GLOBAL, cm, query, kc, vc)
    assert calls == [] and rec == []


def test_cpu_path_declines():
    torch = T._torch()
    cm, query, kc, vc = T._batch(T.GLOBAL, T.MIXED, dtype=torch.bfloat16)
    impl = types.SimpleNamespace(scale=1.0, sliding_window=(-1, -1))
    md = types.SimpleNamespace(block_table=cm.block_table_tensor, seq_lens=cm.seq_lens,
                               query_start_loc=cm.query_start_loc)
    out = torch.zeros_like(query)
    assert P.run_rest_tva(impl, query, kc, vc, out, md, P.Rest(3, 15, 7), 0) is False
    assert not out.any()


# --- fallback rules -------------------------------------------------------------------------------------------------


def _fakes(torch, heads=16, kvh=1, d=512, q_dtype=None, kv_dtype=None, window=0, **impl_over):
    q = types.SimpleNamespace(is_cuda=True, dtype=q_dtype or torch.bfloat16, shape=(100, heads, d))
    kc = types.SimpleNamespace(dtype=kv_dtype or torch.bfloat16, shape=(50, 64, kvh, d))
    impl = types.SimpleNamespace(sliding_window=(window - 1, 0) if window else (-1, -1), **impl_over)
    return impl, q, kc


@pytest.mark.parametrize("over, rest, window, why", [
    ({}, P.Rest(14, 150, 11), 0, None),
    ({}, P.Rest(16, 176, 11), 1024, None),
    ({}, P.Rest(4, 4, 1), 0, None),
    (dict(impl=dict(kv_sharing_target_layer_name="model.layers.40")), P.Rest(14, 150, 11), 0, "draft"),
    (dict(kv="fp8"), P.Rest(14, 150, 11), 0, "KV cache"),
    (dict(impl=dict(_is_per_token_head_quant=True)), P.Rest(14, 150, 11), 0, "quantized"),
    (dict(heads=12, kvh=5), P.Rest(14, 150, 11), 0, "multiple"),
    (dict(d=96), P.Rest(14, 150, 11), 0, "head_dim"),
    ({}, P.Rest(14, 150, 11), 16, "window"),
    ({}, P.Rest(14, 250, 17), 0, "q_len"),
    ({}, P.Rest(3, 33, 11), 0, "requests"),
])
def test_skip_rules(monkeypatch, over, rest, window, why):
    torch = T._torch()
    monkeypatch.setattr(P, "REST_TVA_MAX_Q", 16)
    monkeypatch.setattr(P, "REST_TVA_MIN_REQS", 4)
    kw = dict(heads=over.get("heads", 16), kvh=over.get("kvh", 1), d=over.get("d", 512), window=window)
    if over.get("kv") == "fp8":
        kw["kv_dtype"] = torch.float8_e4m3fn
    impl, q, kc = _fakes(torch, **kw, **over.get("impl", {}))
    got = P.rest_tva_skip(impl, q, kc, rest, window, environ={})
    assert (got is None) if why is None else (why in got), got


def test_skip_tree_steps(monkeypatch):
    torch = T._torch()
    impl, q, kc = _fakes(torch)
    rest = P.Rest(14, 150, 11)
    env = {"G4_TREE_BUDGETS": "25"}
    monkeypatch.delitem(sys.modules, P.TREE_RUNTIME_NAME, raising=False)
    assert "tree" in P.rest_tva_skip(impl, q, kc, rest, 0, environ=env)  # runtime not loaded
    rt = types.SimpleNamespace(bound=True, step=TS.NOT_TREE)
    fake = types.SimpleNamespace(_RT=[rt], NOT_TREE=TS.NOT_TREE)
    monkeypatch.setitem(sys.modules, P.TREE_RUNTIME_NAME, fake)
    assert P.rest_tva_skip(impl, q, kc, rest, 0, environ=env) is None
    for step in (None, TS.TreeStep(n_tree=3, pure=False, max_nodes=26, sample_tree=True)):
        rt.step = step
        assert "tree" in P.rest_tva_skip(impl, q, kc, rest, 0, environ=env)
    rt.step, rt.bound = TS.NOT_TREE, False
    assert "tree" in P.rest_tva_skip(impl, q, kc, rest, 0, environ=env)
    assert P.rest_tva_skip(impl, q, kc, rest, 0, environ={}) is None  # no tree config: the step kind is irrelevant


# --- variant / splits / workspace ------------------------------------------------------------------------------------


def test_served_shapes_pick_fitting_tva_variants():
    for kind, kvh, d in (("global", 1, 512), ("sliding", 8, 256)):
        group = 16 // kvh
        for R in range(4, 65):
            for n in range(1, 17):
                name, sp = TS.tva_default(kind, "chain", R, n, group, kvh, 188)
                assert P._tva_fits(TS.TVA_VARIANTS[name], d), (kind, R, n, name)
                assert 1 <= sp <= TS.TVA_MAX_SPLITS
    assert not P._tva_fits((64, 64, 64, 4, 2, 3), 96)      # chunk does not divide head_dim
    assert not P._tva_fits((64, 64, 64, 4, 2, 9), 256)     # stages > 2 * chunks
    assert not P._tva_fits((64, 64, 64, 4, 2, 3), 1024)    # 16 chunks


def test_own_workspace_views_grow_and_cap():
    torch = T._torch()
    P._REST_WS.clear()
    var = TS.TVA_VARIANTS["t_m64_n64_c64_w4x2_s3"]
    try:
        acc, m, l_, cnt = P._rest_workspace(TS, "global", 14, 11, 16, 1, 512, var, 3, "cpu")
        rp = TS.rows_padded(11, 16, 64)
        assert acc.shape == (14, 3, rp, 512) and m.shape == l_.shape == (14, 3, rp)
        assert cnt.dtype == torch.int32 and cnt.numel() >= 14 * 3 and not cnt.any()
        base = P._REST_WS[("global", "cpu")][0]
        small = P._rest_workspace(TS, "global", 4, 5, 16, 1, 512, var, 2, "cpu")
        assert P._REST_WS[("global", "cpu")][0] is base and small[0].shape == (4, 2, 128, 512)  # reused
        P._rest_workspace(TS, "global", 16, 11, 16, 1, 512, var, 4, "cpu")
        assert P._REST_WS[("global", "cpu")][0].numel() == 16 * 4 * rp * 512  # grown
        assert P._rest_workspace(TS, "global", 64, 16, 16, 1, 512, var, 32, "cpu") is None  # over the cap: DIRECT
    finally:
        P._REST_WS.clear()


# --- engine config ---------------------------------------------------------------------------------------------------


def test_rt_config_is_the_lead_plus_the_flag():
    e, base = EngineConfig.load(LEAD + "-rt"), EngineConfig.load(LEAD)
    assert e.name == LEAD + "-rt"
    assert e.raw["image_patches"] == base.raw["image_patches"] and list(e.args) == list(base.args)
    assert {k: v for k, v in e.env.items() if k not in base.env} == {P.ENV_REST_TVA: "1"}
    assert {k: e.env[k] for k in base.env} == dict(base.env)
    assert e.env["G4_PREFILL_ATTN_MIN_Q"] == "16" and e.env["G4_TVA_CHAIN"] == "global,sliding"
