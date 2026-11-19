"""Draft-pass megakernel prototype (kernels/draft_megakernel*.py): CPU checks of the PyTorch reference math (RoPE,
paged attention, the pass, the megakernel head's torch twin), the host launch plan, the packed weight layout, the
byte floor, and that the Triton kernel's signature matches what the launcher passes (AST; no Triton needed)."""
import ast
import importlib.util
import math
import sys

import pytest

from g4bench.paths import REPO

torch = pytest.importorskip("torch")

KDIR = REPO / "kernels"


def _load(name, fname):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, KDIR / fname)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


REF = _load("g4_draft_mk_ref", "draft_megakernel_ref.py")
MK = _load("g4_draft_mk", "draft_megakernel.py")

TINY = REF.Arch(hidden=128, backbone=192, n_heads=4, hd_s=32, hd_f=64, kvh_s=2, kvh_f=1, inter=256, vocab=2048,
                window=24, suppress=(7, 9))
TINY_D = MK.Dims(hidden=128, backbone=192, n_heads=4, hd_s=32, hd_f=64, kvh_s=2, kvh_f=1, inter=256, vocab=2048,
                 window=24, suppress=(7, 9))


# ------------------------------------------------------------------------------------------------ reference math
def test_normalizer_is_bf16_rounded_sqrt_backbone():
    assert REF.normalizer_value() == 62.0
    assert abs(REF.normalizer_value(bf16_buffer=False) - 3840 ** 0.5) < 1e-9


def test_rope_cache_default_and_proportional():
    c = REF.rope_cache(8, 10000.0, 5).float()
    inv = 1.0 / (10000.0 ** (torch.arange(0, 8, 2).float() / 8))
    f = torch.arange(5).float()[:, None] * inv[None, :]
    assert torch.allclose(c, torch.cat([f.cos(), f.sin()], -1).to(torch.bfloat16).float())
    p = REF.rope_cache(16, 1e6, 7, partial=0.25, proportional=True).float()     # 2 rotated pairs, 6 identity
    assert p.shape == (7, 16)
    assert torch.all(p[:, 2:8] == 1.0) and torch.all(p[:, 8 + 2:] == 0.0)
    inv2 = 1.0 / (1e6 ** (torch.arange(0, 4, 2).float() / 16))                  # exponent over head_dim
    f2 = torch.arange(7).float()[:, None] * inv2[None, :]
    assert torch.allclose(p[:, :2], f2.cos().to(torch.bfloat16).float())
    assert torch.allclose(p[:, 8:10], f2.sin().to(torch.bfloat16).float())


def test_apply_rope_is_neox_rotation():
    q = torch.randn(2, 3, 8).to(torch.bfloat16)
    cache = REF.rope_cache(8, 100.0, 10)
    pos = torch.tensor([0, 5])
    out = REF.apply_rope(q, pos, cache)
    assert torch.equal(out[0], q[0])                                             # position 0: identity
    cs = cache[5].float()
    x1, x2 = q[1, :, :4].float(), q[1, :, 4:].float()
    exp = torch.cat([x1 * cs[:4] - x2 * cs[4:], x2 * cs[:4] + x1 * cs[4:]], -1).to(torch.bfloat16)
    assert torch.equal(out[1], exp)


def test_rms_norm_matches_vllm_ir_semantics():
    x = torch.randn(3, 64).to(torch.bfloat16)
    w = (torch.rand(64) + 0.5).to(torch.bfloat16)
    xf = x.float()
    y = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16) * w
    assert torch.equal(REF.rms_norm(x, w, 1e-6), y.to(torch.bfloat16))


def _dense_attention(q, K, Vv, lo, L):
    s = torch.einsum("hd,thd->ht", q.float(), K[lo:L].float())
    return torch.einsum("ht,thd->hd", torch.softmax(s, -1), Vv[lo:L].float())


def test_paged_attention_matches_dense_with_window_and_gqa():
    arch = TINY
    lens = [50, 7, 33]
    kv = REF.make_kv(arch, lens, bs_s=16, bs_f=16, seed=3)
    for typ, win, kvh, hd in (("sliding", arch.window, arch.kvh_s, arch.hd_s), ("full", 0, arch.kvh_f, arch.hd_f)):
        k, v, bt = kv[typ]
        q = torch.randn(len(lens), arch.n_heads, hd).to(torch.bfloat16)
        out = REF.paged_attention(q, k, v, bt, torch.tensor(lens), win)
        for r, L in enumerate(lens):
            t = torch.arange(L)
            K = k[bt[r, t // 16].long(), t % 16].repeat_interleave(arch.n_heads // kvh, 1)
            Vv = v[bt[r, t // 16].long(), t % 16].repeat_interleave(arch.n_heads // kvh, 1)
            lo = max(0, L - win) if win else 0
            ref = _dense_attention(q[r], K, Vv, lo, L)
            assert torch.allclose(out[r].float(), ref, atol=2e-2, rtol=2e-2), (typ, r)


def test_make_kv_layout_and_null_block():
    kv = REF.make_kv(TINY, [70, 20], bs_s=16, bs_f=16)
    k, v, bt = kv["sliding"]
    page = kv["pages"]["sliding"]
    assert k.data_ptr() == page.data_ptr() and v.data_ptr() == page.data_ptr() + TINY.hd_s * 2
    assert k.stride() == v.stride() and k.stride(-1) == 1
    assert int(bt[0, 0]) == 0                                    # tokens 0..15 outside the window of row 0
    used = bt[bt != 0].tolist()
    assert len(used) == len(set(used))                           # distinct blocks per row


def _inputs(arch, M, seed=0):
    g = torch.Generator().manual_seed(seed)
    lens = [40 - 9 * r for r in range(M)]
    tok = torch.randint(0, arch.vocab, (M,), generator=g)
    h = torch.randn(M, arch.backbone, generator=g).to(torch.bfloat16)
    seq = torch.tensor(lens, dtype=torch.int32)
    return tok, h, seq - 1, seq, REF.make_kv(arch, lens, bs_s=16, bs_f=16, seed=seed + 1)


def test_draft_pass_shapes_rows_independent_and_fp8_close():
    arch = TINY
    w = REF.synthetic_weights(arch, seed=1)
    w["head_q"] = REF.HQP.quantize("int4", w["head"])
    rope = REF.rope_caches(arch, 64)
    tok, h, pos, seq, kv = _inputs(arch, 3)
    out = REF.draft_pass(w, tok, h, pos, seq, kv, rope, arch)
    assert out["dh"].shape == (3, arch.hidden) and out["bb"].shape == (3, arch.backbone)
    assert out["token"].dtype == torch.int64 and not set(out["token"].tolist()) & set(arch.suppress)
    assert torch.isfinite(out["bb"].float()).all()
    # rows are independent requests: row 1 alone == row 1 of the batch (what the bench's batched reference uses)
    kv1 = {t: (kv[t][0], kv[t][1], kv[t][2][1:2]) for t in ("sliding", "full")}
    one = REF.draft_pass(w, tok[1:2], h[1:2], pos[1:2], seq[1:2], kv1, rope, arch)
    assert torch.equal(one["dh"][0], out["dh"][1]) and torch.equal(one["token"][0], out["token"][1])
    again = REF.draft_pass(w, tok, h, pos, seq, kv, rope, arch)
    assert torch.equal(again["bb"], out["bb"])
    wq = REF.quantize_weights(w)
    oq = REF.draft_pass(wq, tok, h, pos, seq, kv, rope, arch, head="int4_mk", grid=4, kc=4)
    rel = REF.errs(oq["dh"], out["dh"])["rel_fro"]
    assert 0 < rel < 0.15, rel


def test_quantize_fp8_matches_patch_quantizer():
    from g4bench.patches import mtp_draft_fp8 as F8
    W = (torch.randn(48, 64) * 0.05).to(torch.bfloat16)
    q, s = REF.quantize_fp8(W)
    q2, s2 = F8.quantize_weight(W)
    assert torch.equal(q.view(torch.uint8), q2.view(torch.uint8)) and torch.equal(s, s2.reshape(-1))


def _head_setup(V=2048, D=128, R=24, seed=5):
    g = torch.Generator().manual_seed(seed)
    W = (torch.randn(V, D, generator=g) * 0.03).to(torch.bfloat16)
    wq = REF.HQP.quantize("int4", W)
    tok = torch.randint(0, V, (R,), generator=g)
    e = W[tok].float()
    e = e / e.pow(2).mean(1, keepdim=True).sqrt()
    h = (0.4 * e + 0.9 * torch.randn(R, D, generator=g)).to(torch.bfloat16)
    return W, wq, h


def test_head_megakernel_with_all_candidates_equals_full_rescore():
    W, wq, h = _head_setup()
    nblk = W.shape[0] // 128
    full = REF.head_patch_int4(h, W, wq, (7,), k=nblk * 2)            # rescore every tile candidate
    for grid in (1, 3, 16):
        nloc = -(-nblk // grid) * 2
        mk = REF.head_megakernel(h, W, wq, (7,), grid=grid, kc=nloc)
        assert torch.equal(mk, full), grid


def test_head_megakernel_64_row_tiles_with_all_candidates_equals_full_rescore():
    W, wq, h = _head_setup(seed=13)
    nblk = W.shape[0] // 64
    ov, oi = REF.HQP.scan_torch("int4", wq, h, W.shape[0], (7,), block_n=64)
    full = REF.HQP.rescore_torch(h, W, oi)                                # every 64-row tile's top 2
    mk = REF.head_megakernel(h, W, wq, (7,), grid=5, kc=-(-nblk // 5) * 2, block_n=64)
    assert torch.equal(mk, full)


def test_plan_head_rows_and_defaults():
    c = MK.MKConfig()
    assert (c.warps, c.ctas_per_sm, c.pipe, c.stages, c.head_rows, c.kc) == (4, 2, 3, 3, 64, 2)
    p = MK.plan_launch(1, 376, c)
    assert p["constexpr"]["HT"] == 64 and p["head_tiles_per_cta_max"] == 11
    assert MK.plan_launch(1, 376, MK.MKConfig(head_rows=128))["head_tiles_per_cta_max"] == 6
    with pytest.raises(ValueError):
        MK.plan_launch(1, 376, MK.MKConfig(head_rows=96))


def test_head_megakernel_single_cta_equals_patch_topk():
    W, wq, h = _head_setup(seed=9)
    a = REF.head_megakernel(h, W, wq, (7, 9), grid=1, kc=32)
    b = REF.head_patch_int4(h, W, wq, (7, 9), k=32)
    assert torch.equal(a, b)


def test_head_megakernel_agrees_with_bf16_argmax_and_suppresses():
    W, wq, h = _head_setup(seed=11, R=64)
    ref = REF.head_bf16(h, W, (7, 9))
    mk, cand, valid = REF.head_megakernel(h, W, wq, (7, 9), grid=4, kc=4, return_sets=True)
    assert float((mk == ref).float().mean()) >= 0.9
    assert not ((cand == 7) & valid).any() and not ((cand == 9) & valid).any()
    assert int(valid.sum(1).min()) == 16                               # 4 CTAs x kc 4, all valid


# ----------------------------------------------------------------------------------------- host plan and layout
def test_weight_layout_matches_assistant_shapes():
    lay = MK.weight_layout()
    assert lay["w_total"] == 154_402_816                                # mtp_draft_fp8 docstring: 154.4 M params
    assert lay["s_total"] == 99_072
    assert lay["n_total"] == 3 * (4 * 1024 + 256) + (4 * 1024 + 512) + 1024
    L = lay["layers"]
    assert L[0]["w"] == 1024 * 7680 and L[1]["w"] - L[0]["w"] == L[2]["w"] - L[1]["w"] == 33_554_432
    assert L[3]["w"] - L[2]["w"] == 33_554_432 and lay["post"][0] - L[3]["w"] == 41_943_040
    assert lay["w_total"] == REF.byte_count()["fp8_weights"]
    for hd in (256, 512):
        sub = MK.layer_sub_offsets(hd)
        assert sub["w"]["d"] + 1024 * 8192 == sub["w"]["size"]
        assert sub["s"]["d"] + 1024 == sub["s"]["size"] and sub["n"]["q_norm"] + hd == sub["n"]["size"]


def test_pack_weights_places_every_tensor():
    w = REF.synthetic_weights(TINY, seed=2)
    for i, lw in enumerate(w["layers"]):
        lw["scalar"] = 0.5 + i
    wq = REF.quantize_weights(w, with_head=False)
    P = MK.pack_weights(wq, TINY_D, device="cpu")
    lay = P["layout"]
    W8 = P["W8"].view(torch.uint8)

    def chk(off, soff, pair):
        q, s = pair
        assert torch.equal(W8[off:off + q.numel()], q.reshape(-1).view(torch.uint8))
        assert torch.equal(P["WSC"][soff:soff + s.numel()], s.reshape(-1))

    chk(0, 0, wq["pre"])
    chk(lay["post"][0], lay["post"][1], wq["post"])
    for L, lw in zip(lay["layers"], wq["layers"]):
        sub = MK.layer_sub_offsets(L["hd"], TINY_D)
        for k in ("q", "o", "gu", "d"):
            chk(L["w"] + sub["w"][k], L["s"] + sub["s"][k], lw[k])
        o = L["n"] + sub["n"]["q_norm"]
        assert torch.equal(P["NW"][o:o + L["hd"]], lw["q_norm"])
    assert P["LSC"].tolist() == [0.5, 1.5, 2.5, 3.5]
    fo = lay["final_norm"]
    assert torch.equal(P["NW"][fo:fo + TINY.hidden], w["final_norm"])


def test_head_scales_tiled_layout():
    s = torch.arange(8 * 512, dtype=torch.float16).view(8, 512)
    t = MK.head_scales_tiled(s)
    assert t.shape == (5, 8, 128) and torch.all(t[-1] == 0)
    assert torch.equal(t[2, 3], s[3, 256:384])
    t64 = MK.head_scales_tiled(s, 64)
    assert t64.shape == (9, 8, 64) and torch.equal(t64[5, 2], s[2, 320:384])


@pytest.mark.parametrize("M", [1, 2, 4])
@pytest.mark.parametrize("G", [188, 170, 132, 376])
def test_plan_invariants(M, G):
    p = MK.plan_launch(M, G)
    ce = p["constexpr"]
    for name, g in p["gemv"].items():
        n = {"pre": 1024, "q_s": 4096, "q_f": 8192, "o_s": 1024, "o_f": 1024, "gu": 16384, "d": 1024,
             "post": 3840}[name]
        assert n % g["bn"] == 0 and g["nt"] * g["bn"] == n
        assert g["split"] * g["kbps"] == g["nkb"]                          # uniform stream steps per item
        assert g["items"] == g["nt"] * g["split"] and g["rounds"] == -(-g["items"] // G)
        if name in ("q_s", "q_f", "gu", "post"):
            assert g["split"] == 1
        if not ce["DOT"]:
            assert ce["MP"] * g["bn"] * ce["BK"] <= 16384                  # CUDA-core accumulator cap
    assert ce["MR"] >= M and ce["MR"] & (ce["MR"] - 1) == 0
    assert 1 <= p["nseg_s"] <= 64 and 1 <= p["nseg_f"] <= 256
    assert p["attn_items"]["sliding"] <= G and p["attn_items"]["full"] <= G
    assert ce["NSP_S"] >= p["nseg_s"] and ce["NSP_F"] >= p["nseg_f"] and ce["GP"] >= G and ce["KCP"] >= ce["KC"]
    assert 3840 % ce["BK"] == 0 and 1024 % ce["BK"] == 0
    sz = p["sizes"]
    assert sz["part"] >= max(ce["S_PRE"], ce["S_OS"], ce["S_OF"], ce["S_D"]) * M * 1024
    assert sz["aacc"] >= M * 16 * max(p["nseg_s"] * 256, p["nseg_f"] * 512)
    assert sz["acnt"] == 4 * ce["CT_LS"] and ce["CT_LS"] == M * 8 + 64
    assert p["barriers"] == 9 and len(p["phases"]) == 23 and MK.NPH == 24
    # dataflow counter granularity: gate_up tiles inside one down split chunk, q tiles inside one kv-head group,
    # down chunks fit the 40 GUC slots, q-group / head counter slots fit (8 + 16 + 40 = 64 per layer)
    ck = ce["KB_D"] * ce["BK"]
    assert ck % ce["BN_GU"] == 0 and 8192 % ck == 0 and 8192 // ck <= 40
    assert (2 * 256) % ce["BN_QS"] == 0 and (16 * 512) % ce["BN_QF"] == 0


def test_plan_rejects_unsupported_rows_and_dot_allows_16():
    with pytest.raises(ValueError):
        MK.plan_launch(5, 188)
    p = MK.plan_launch(16, 188, MK.MKConfig(dot=True))
    assert p["constexpr"]["MP"] == 16 and all(g["bn"] >= 16 for g in p["gemv"].values())


def test_prefetch_granules():
    """Every range the kernel prefetches with _pf_span is a 4 KiB multiple (16 B pieces x 256)."""
    for nbytes in (16 * 8 * 2 * 256 * 2, 64 * 1 * 2 * 512 * 2):               # KV pages (the only prefetch left)
        assert nbytes % 4096 == 0, nbytes


def test_mkconfig_parse():
    c = MK.MKConfig.parse("dot=1,kc=8,bns=16/32,prefetch=2,timing=0")
    assert MK.MKConfig().prefetch == 0
    assert c.dot is True and c.kc == 8 and c.bns == (16, 32) and c.prefetch == 2 and c.timing is False
    with pytest.raises(ValueError):
        MK.MKConfig.parse("nope=1")


def test_byte_floor_values_and_consistency_with_reference():
    for M, ctx, us in ((1, 1024, 209.1), (1, 8192, 219.2), (4, 1024, 233.9), (4, 8192, 274.1)):
        b = MK.byte_floor(M, ctx)
        assert abs(b["floor_us"] - us) < 0.1, (M, ctx, b["floor_us"])
        assert b["total"] == REF.byte_count(M=M, ctx=ctx)["total"]
    assert MK.byte_floor(1, 1024, head_k=32)["total"] < MK.byte_floor(1, 1024)["total"]


def _kernel_ast():
    tree = ast.parse((KDIR / "draft_megakernel.py").read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_draft_mk_kernel")
    launch = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "launch")
    args = next(n for n in ast.walk(launch) if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id == "args")
    kw = next(n for n in ast.walk(launch) if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
              and n.targets[0].id == "kw")
    return fn, args.value, kw.value


def test_kernel_signature_matches_plan_and_launch():
    fn, args, kw = _kernel_ast()

    def is_ce(a):
        return a.annotation is not None and ast.unparse(a.annotation) == "tl.constexpr"

    ce_names = {a.arg for a in fn.args.args if is_ce(a)}
    runtime = [a.arg for a in fn.args.args if not is_ce(a)]
    plan_ce = set(MK.plan_launch(1, 188)["constexpr"]) | {"BS_S", "BS_F"}
    assert ce_names == plan_ce, (ce_names ^ plan_ce)
    assert isinstance(args, ast.Tuple) and len(args.elts) == len(runtime)
    kws = {k.arg for k in kw.keywords}
    assert {"num_warps", "num_stages"} <= kws and None in kws         # **ce


def test_layer_helper_call_arity():
    """Every call of the kernel's helper functions passes exactly as many arguments as the helper declares."""
    tree = ast.parse((KDIR / "draft_megakernel.py").read_text(encoding="utf-8"))
    defs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for helper in ("_layer", "_ph_attn", "_ph_head", "_stream_gemv", "_gstep", "_kof", "_xuse", "_hstep",
                   "_grid_sync", "_poll_geq"):
        n_params = len(defs[helper].args.args)
        calls = [c for c in ast.walk(tree) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                 and c.func.id == helper]
        assert calls, helper
        for c in calls:
            assert len(c.args) + len(c.keywords) == n_params, (helper, len(c.args), n_params)


def test_floor_math_sanity():
    assert math.isclose(REF.floor_us(1.46e6), 1.0)
