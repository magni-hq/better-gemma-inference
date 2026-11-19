"""PyTorch ground truth for ONE Gemma 4 12B MTP draft pass (google/gemma-4-12B-it-assistant), on explicit tensors.

Numerics reference for the persistent megakernel (kernels/draft_megakernel.py) and its bench
(kernels/draft_megakernel_bench.py). Pure torch (CPU or CUDA); nothing here launches Triton. Importable as a plain
module (tests load it by path, the bench as ``g4_draft_mk_ref``).

What one draft pass computes in vLLM v0.33.0 (verified against the tag's sources, 2026-11-19):
  * Inputs per request row r (Model Runner V2, ``TargetDependentARSpeculator._run_model`` /
    ``_generate_draft``, v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py 374-438, 634-683): the previous
    draft token id (``input_ids``), the previous pass's BACKBONE hidden state [3840] (``self.hidden_states``; for the
    first pass the target's), ``positions`` and the attention metadata. ``Gemma4Speculator.advance_draft_positions``
    is False (gemma4/speculator.py 51-55): positions and seq_lens stay FIXED for all draft passes of an engine step
    (Q-only drafter, no new KV slots). So every pass of a step attends over the same target KV.
  * ``Gemma4MultiTokenPredictor.forward`` (gemma4_mtp.py 412-446):
      e   = embed_tokens(tok) * normalizer     embed_tokens is the TARGET's [262144, 3840] embedding after
                                               ``_share_embeddings`` (gemma4/speculator.py 170-187); normalizer =
                                               torch.tensor(3840 ** 0.5) created under vLLM's default dtype (bf16)
                                               -> 62.0 (ASSUMPTION: bf16 default dtype at construction; see
                                               ``normalizer_value``)
      x   = cat([e, h_in]) [7680] -> pre_projection [1024, 7680] (no bias)
      4 x Gemma4MTPDecoderLayer (gemma4_mtp.py 284-312), plain RMSNorm w * x / rms (vllm ir.ops.rms_norm: fp32
          normalise, round to bf16, times bf16 weight), eps 1e-6:
            res = h; t = input_layernorm(h)
            q = q_proj(t) [16 * hd]; per-head q_norm (RMSNorm(hd)); RoPE (neox) at ``positions``
            o = attention(q, target KV), scale 1.0, no soft-cap  (Gemma4MTPAttention: Q-only, KV-shared)
            h = post_attention_layernorm(o_proj(o)) + res; res = h
            h = post_feedforward_layernorm(down(GELU_tanh(gate) * up)(pre_feedforward_layernorm(h))) + res
            h = h * layer_scalar   (buffer [1], loaded from the checkpoint)
      dh  = norm(h) [1024]                     draft hidden: the head's input (``last_hidden_states``)
      bb  = post_projection(dh) [3840]         backbone hidden: next pass's ``hidden_states`` input
  * Layers 0-2 are sliding (hd 256, 8 KV heads, window 1024, RoPE theta 1e4 default); layer 3 is full attention
    (hd 512 = global_head_dim, num_global_key_value_heads = 1, RoPE "proportional": theta 1e6, partial factor 0.25,
    frequencies use head_dim as denominator, the other 3/4 of the pairs are identity; rotary_embedding/gemma4_rope.py).
    ``_setup_gemma4_kv_sharing`` maps every draft layer to the LAST non-shared target layer of the same type: target
    (48 layers, full every 6th) layer 46 for the 3 sliding draft layers (all three read the SAME cache) and layer 47
    for the full one. The target's ``attention_k_eq_v`` only changes how the TARGET fills its cache (K = RoPE(k_norm(x
    Wk)), V = v_norm(x Wk)); the cache still holds separate K and V, so the drafter simply reads K and V pages.
    The drafter writes no KV. Cache (TRITON_ATTN, forced for Gemma 4): logical [blocks, block_size, kv_heads, hd] for
    K and V (views of one [blocks, block_size, kv_heads, 2 * hd] page tensor), BF16 ("auto" KV dtype), block size 16
    (sliding group) / 64 (full group) in serving.
    Mask (decode, query position = seq_len - 1): keys [max(0, L - 1024), L) for sliding, [0, L) for full.
  * Head: tied [262144, 1024] BF16 draft embedding; upstream argmax with suppress_tokens (258883, 258882) at -inf.
    Our serving path (``mtp_draft_head_q``, INT4) scans an INT4 copy (group 128 along K, fp16 scales [8, V]), keeps
    the top 2 per 128-row vocab tile, ``torch.topk`` 32 of those, rescores the 32 exactly in BF16 (fp32 dot rounded
    to BF16), argmax, ties -> lowest id.  The megakernel keeps the same per-tile top 2, then per CTA the top ``kc``
    (default 4) of its tiles' candidates, and rescores ALL G * kc candidates exactly (see ``head_megakernel``).

Rounding model (both this file and the megakernel): every tensor that a vLLM module returns is BF16 (linear outputs
from fp32 accumulation, norm outputs, residual sums, RoPE output, GELU*up output); pointwise math inside one fused
step is fp32 with one final rounding (what Inductor emits for vLLM's compiled draft). Attention softmax is fp32
over all keys (vLLM's unified_attention additionally rounds P to BF16 before P @ V; the reference does not).

Linear weights may be BF16 tensors [N, K] (upstream numerics) or ``(q, s)`` FP8 pairs (q e4m3fn [N, K], s fp32 [N]
or [N, 1]: the W8A16 serving numerics, dequantised in fp32), so the same pass gives "BF16 truth" and
"same-quantized-operands truth".
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
try:
    from g4bench.patches import mtp_draft_head_q as HQP      # INT4 quantizer + torch scan/rescore of the patch
except Exception:  # noqa: BLE001
    sys.path.insert(0, str(HERE.parent / "src"))
    from g4bench.patches import mtp_draft_head_q as HQP     # noqa: E402

BF16 = torch.bfloat16
BIG = 1 << 30
FP8_MAX = 448.0
FP8_MIN_SCALE = 1.0 / (FP8_MAX * 512.0)   # = mtp_draft_fp8.MIN_SCALE


@dataclass(frozen=True)
class Arch:
    """Draft architecture. Defaults: google/gemma-4-12B-it-assistant (docs/sources/...assistant.config.json)."""
    hidden: int = 1024
    backbone: int = 3840
    n_heads: int = 16
    hd_s: int = 256
    hd_f: int = 512
    kvh_s: int = 8
    kvh_f: int = 1
    inter: int = 8192
    vocab: int = 262144
    window: int = 1024
    layer_types: tuple = ("sliding", "sliding", "sliding", "full")
    eps: float = 1e-6
    theta_s: float = 10000.0
    theta_f: float = 1_000_000.0
    partial_f: float = 0.25
    suppress: tuple = (258883, 258882)

    @property
    def n_layers(self) -> int:
        return len(self.layer_types)

    def hd(self, l: int) -> int:
        return self.hd_s if self.layer_types[l] == "sliding" else self.hd_f

    def kvh(self, l: int) -> int:
        return self.kvh_s if self.layer_types[l] == "sliding" else self.kvh_f


ARCH = Arch()


def normalizer_value(arch: Arch = ARCH, bf16_buffer: bool = True) -> float:
    """sqrt(backbone) as vLLM's buffer holds it: ``torch.tensor(x)`` under the bf16 default dtype -> 62.0 for 3840."""
    v = arch.backbone ** 0.5
    return float(torch.tensor(v, dtype=BF16).float()) if bf16_buffer else v


# ------------------------------------------------------------------------------------------------------ primitives
def rnd(x):
    """Round to BF16 and back to fp32 (one module boundary)."""
    return x.to(BF16).float()


def rms_norm(x, w, eps: float):
    """vllm ir.ops.rms_norm: fp32 normalise, round to the weight dtype, times weight, BF16 out. w None: no weight."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if w is None:
        return y.to(BF16)
    return (y.to(BF16).float() * w.float()).to(BF16)


def linear(x, w):
    """BF16 out, fp32 accumulation. w: BF16 [N, K] or (q fp8 [N, K], s fp32 [N] / [N, 1])."""
    if isinstance(w, (tuple, list)):
        q, s = w
        return (x.float() @ (q.float() * s.reshape(-1, 1).float()).t()).to(BF16)
    return F.linear(x.float(), w.float()).to(BF16)


def gelu_tanh_mul(gu):
    """GeluAndMul(approximate="tanh") on a BF16 [.., 2I] tensor: fp32 math, one rounding."""
    i = gu.shape[-1] // 2
    g, u = gu[..., :i].float(), gu[..., i:].float()
    return (F.gelu(g, approximate="tanh") * u).to(BF16)


def rope_cache(head: int, base: float, max_pos: int, partial: float = 1.0, proportional: bool = False,
               device=None):
    """vLLM's BF16 cos|sin cache [max_pos, head] (RotaryEmbeddingBase._compute_cos_sin_cache, neox, then .to(bf16)).
    proportional (Gemma4RotaryEmbedding): exponents over ``head``, rotary_dim = int(head * partial), the remaining
    head/2 - rotary_dim/2 frequencies are 0 (cos 1, sin 0); the cache always spans the full head."""
    if proportional:
        ang = int(head * partial) // 2
        inv = 1.0 / (base ** (torch.arange(0, 2 * ang, 2, dtype=torch.float, device=device) / head))
        inv = torch.cat([inv, torch.zeros(head // 2 - ang, dtype=torch.float, device=device)])
    else:
        rot = int(head * partial)
        inv = 1.0 / (base ** (torch.arange(0, rot, 2, dtype=torch.float, device=device) / rot))
    t = torch.arange(max_pos, dtype=torch.float, device=device)
    f = torch.einsum("i,j->ij", t, inv)
    return torch.cat([f.cos(), f.sin()], -1).to(BF16)


def rope_caches(arch: Arch, max_pos: int, device=None) -> dict:
    return {"sliding": rope_cache(arch.hd_s, arch.theta_s, max_pos, device=device),
            "full": rope_cache(arch.hd_f, arch.theta_f, max_pos, arch.partial_f, proportional=True, device=device)}


def apply_rope(q, pos, cache):
    """Neox rotate-half on q [M, H, hd] BF16 with the BF16 cache rows at ``pos`` [M]; fp32 math, BF16 out."""
    hd = q.shape[-1]
    cs = cache[pos.long()].float()                       # [M, hd]
    cos, sin = cs[:, None, : hd // 2], cs[:, None, hd // 2:]
    x1, x2 = q[..., : hd // 2].float(), q[..., hd // 2:].float()
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(BF16)


def paged_attention(q, k_cache, v_cache, block_table, seq_lens, window: int = 0, stats: list | None = None):
    """Decode attention of q [M, NQ, hd] (BF16, query position seq_len - 1) over a paged cache k/v [blocks, bs, kvh,
    hd] (any strides) with block_table [M, max_blocks]. window > 0: keys [L - window, L). Scale 1.0, fp32 softmax,
    BF16 out [M, NQ, hd]."""
    M, NQ, hd = q.shape
    bs, kvh = k_cache.shape[1], k_cache.shape[2]
    out = torch.empty_like(q)
    for r in range(M):
        L = int(seq_lens[r])
        lo = max(0, L - window) if window else 0
        t = torch.arange(lo, L, device=q.device)
        blk = block_table[r, t // bs].long()
        K = k_cache[blk, t % bs].float().repeat_interleave(NQ // kvh, dim=1)    # [T, NQ, hd]
        Vv = v_cache[blk, t % bs].float().repeat_interleave(NQ // kvh, dim=1)
        s = torch.einsum("hd,thd->ht", q[r].float(), K)
        p = torch.softmax(s, dim=-1)
        if stats is not None:
            stats.append(float(p.max(-1).values.mean()))
        out[r] = torch.einsum("ht,thd->hd", p, Vv).to(BF16)
    return out


# ------------------------------------------------------------------------------------------------------------ head
def head_bf16(h, W, suppress=()):
    """Upstream: BF16 logits, suppressed ids -inf, first-max argmax (= mtp_draft_head_q.reference_argmax)."""
    return HQP.reference_argmax(h, W, suppress)


def head_patch_int4(h, W, wq: dict, suppress=(), k: int = 32):
    """The serving head (mtp_draft_head_q v1, INT4): per-tile top 2 -> topk k -> exact BF16 rescore."""
    ov, oi = HQP.scan_torch("int4", wq, h, W.shape[0], suppress)
    pos = torch.topk(ov, min(k, ov.shape[1]), dim=1, sorted=False).indices
    return HQP.rescore_torch(h, W, torch.gather(oi, 1, pos))


def head_megakernel(h, W, wq: dict, suppress=(), grid: int = 188, kc: int = 4, topt: int = HQP.TOPT,
                    block_n: int = HQP.BLOCK_N, return_sets: bool = False):
    """The megakernel's head algorithm in torch: INT4 scan, top ``topt`` per 128-row tile (same math as the patch);
    vocab tile b belongs to CTA b % grid, which visits its tiles in increasing b and keeps the top ``kc`` candidates
    (value desc, arrival order on ties; -inf never kept); every kept candidate of every CTA is rescored exactly
    (fp32 dot -> BF16), argmax over all of them, ties -> lowest id."""
    V = W.shape[0]
    ov, oi = HQP.scan_torch("int4", wq, h, V, suppress, topt=topt, block_n=block_n)   # [M, nblk * topt]
    M, nc = ov.shape
    nblk = nc // topt
    nloc = -(-nblk // grid) * topt
    j = torch.arange(nc, device=h.device)
    b = j // topt
    cta = b % grid
    loc = (b // grid) * topt + j % topt
    Vm = torch.full((M, grid, nloc), float("-inf"), device=h.device)
    Im = torch.full((M, grid, nloc), BIG, dtype=torch.long, device=h.device)
    Vm[:, cta, loc] = ov.float()
    Im[:, cta, loc] = oi.long()
    sv, si = torch.sort(Vm, dim=-1, descending=True, stable=True)
    kk = min(kc, nloc)
    keep_v = sv[..., :kk]
    keep_i = torch.gather(Im, -1, si[..., :kk])                                          # [M, grid, kc]
    valid = keep_v > float("-inf")
    cand = torch.where(valid, keep_i, torch.zeros_like(keep_i)).reshape(M, -1)
    ex = torch.bmm(W[cand].float(), h.float().unsqueeze(-1)).squeeze(-1)                 # [M, grid * kc]
    ex = torch.where(valid.reshape(M, -1), ex.to(BF16).float(), torch.full_like(ex, float("-inf")))
    mx = ex.max(1, keepdim=True).values
    tok = torch.where(ex == mx, cand, torch.full_like(cand, BIG)).min(1).values
    tok = torch.where(tok >= BIG, cand[:, 0], tok)
    return (tok, cand, valid.reshape(M, -1)) if return_sets else tok


# ------------------------------------------------------------------------------------------------------- the pass
def draft_pass(w: dict, tok, h_in, pos, seq_lens, kv: dict, rope: dict, arch: Arch = ARCH, head: str = "bf16",
               normalizer: float | None = None, head_k: int = 32, grid: int = 188, kc: int = 4,
               trace: dict | None = None) -> dict:
    """One draft pass for M rows. w: {"emb" [V, E] (target embedding), "pre", "layers": [{"q", "o", "gu", "d",
    "in_ln", "post_attn_ln", "pre_ff_ln", "post_ff_ln", "q_norm", "scalar"}], "final_norm", "post", "head" [V, H]
    BF16, "head_q" (INT4 dict, for the int4 heads)}; linears BF16 or (q, s). kv: {"sliding": (k, v, block_table),
    "full": (k, v, block_table)}. head: "bf16" | "int4_patch" | "int4_mk" | "none".
    trace (dict): filled with "h" (residual stream after pre_projection and after every layer) and "attn_pmax"
    (mean max softmax probability per layer: ~1 means near-argmax attention, which amplifies tiny q changes).
    Returns {"dh" [M, H], "bb" [M, E] BF16, "token" int64 [M] (or None)}."""
    M = tok.shape[0]
    nrm = normalizer_value(arch) if normalizer is None else normalizer
    e = (w["emb"][tok.long()].float() * nrm).to(BF16)
    h = linear(torch.cat([e, h_in.to(BF16)], -1), w["pre"])
    if trace is not None:
        trace.update({"h": [h], "attn_pmax": []})
    for l, lw in enumerate(w["layers"]):
        hd, typ = arch.hd(l), arch.layer_types[l]
        res = h
        t = rms_norm(res, lw["in_ln"], arch.eps)
        q = linear(t, lw["q"]).view(M, arch.n_heads, hd)
        q = apply_rope(rms_norm(q, lw["q_norm"], arch.eps), pos, rope[typ])
        kc_, vc_, bt = kv[typ]
        st_: list = []
        o = paged_attention(q, kc_, vc_, bt, seq_lens, arch.window if typ == "sliding" else 0, st_)
        if trace is not None:
            trace["attn_pmax"].append(sum(st_) / max(1, len(st_)))
        a = linear(o.reshape(M, -1), lw["o"])
        h = (rms_norm(a, lw["post_attn_ln"], arch.eps).float() + res.float()).to(BF16)
        res = h
        t = rms_norm(h, lw["pre_ff_ln"], arch.eps)
        d = linear(gelu_tanh_mul(linear(t, lw["gu"])), lw["d"])
        h = (rms_norm(d, lw["post_ff_ln"], arch.eps).float() + res.float()).to(BF16)
        h = (h.float() * float(lw["scalar"])).to(BF16)
        if trace is not None:
            trace["h"].append(h)
    dh = rms_norm(h, w["final_norm"], arch.eps)
    bb = linear(dh, w["post"])
    if head == "bf16":
        token = head_bf16(dh, w["head"], arch.suppress)
    elif head == "int4_patch":
        token = head_patch_int4(dh, w["head"], w["head_q"], arch.suppress, head_k)
    elif head == "int4_mk":
        token = head_megakernel(dh, w["head"], w["head_q"], arch.suppress, grid, kc)
    elif head == "none":
        token = None
    else:
        raise ValueError(f"unknown head {head!r}")
    return {"dh": dh, "bb": bb, "token": token}


# ----------------------------------------------------------------------------------------------- weights and KV
LINEARS = ("q", "o", "gu", "d")


def quantize_fp8(W):
    """= mtp_draft_fp8.quantize_weight: per-output-channel e4m3fn, scale amax/448 (floor 1/(448*512)); s [N] fp32."""
    wf = W.float()
    s = (wf.abs().amax(1, keepdim=True) / FP8_MAX).clamp_min(FP8_MIN_SCALE)
    return (wf / s).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).contiguous(), s.reshape(-1).contiguous()


def quantize_weights(w: dict, with_head: bool = True) -> dict:
    """Same dict with every draft linear as an FP8 (q, s) pair (pre/post/q/o/gu/d) and the INT4 head copy."""
    out = dict(w)
    out["pre"], out["post"] = quantize_fp8(w["pre"]), quantize_fp8(w["post"])
    out["layers"] = [dict(lw, **{k: quantize_fp8(lw[k]) for k in LINEARS}) for lw in w["layers"]]
    if with_head and "head_q" not in w:
        out["head_q"] = HQP.quantize("int4", w["head"])
    return out


def synthetic_weights(arch: Arch = ARCH, seed: int = 0, device=None, emb=None) -> dict:
    """Random draft weights with plausible scales (linears ~ N(0, 1/K), norms ~ 1, embeddings ~ 0.03)."""
    g = torch.Generator(device="cpu").manual_seed(seed)

    def rn(*shape, std=1.0, mean=0.0):
        return (torch.randn(*shape, generator=g) * std + mean).to(BF16).to(device)

    H, E, NQ, I = arch.hidden, arch.backbone, arch.n_heads, arch.inter
    w = {"emb": emb if emb is not None else rn(arch.vocab, E, std=0.03),
         "pre": rn(H, 2 * E, std=(2 * E) ** -0.5), "post": rn(E, H, std=H ** -0.5),
         "final_norm": rn(H, std=0.1, mean=1.0), "head": rn(arch.vocab, H, std=0.03), "layers": []}
    for l in range(arch.n_layers):
        hd = arch.hd(l)
        w["layers"].append({"q": rn(NQ * hd, H, std=H ** -0.5), "o": rn(H, NQ * hd, std=(NQ * hd) ** -0.5),
                            "gu": rn(2 * I, H, std=H ** -0.5), "d": rn(H, I, std=I ** -0.5),
                            "in_ln": rn(H, std=0.1, mean=1.0), "post_attn_ln": rn(H, std=0.1, mean=1.0),
                            "pre_ff_ln": rn(H, std=0.1, mean=1.0), "post_ff_ln": rn(H, std=0.1, mean=1.0),
                            "q_norm": rn(hd, std=0.1, mean=1.0), "scalar": 1.0})
    return w


def make_kv(arch: Arch, ctx_lens, bs_s: int = 16, bs_f: int = 64, seed: int = 1, device=None, k_std: float = 0.25):
    """Synthetic target KV in TRITON_ATTN layout: per group one page tensor [blocks, bs, kvh, 2 * hd] (K | V per
    head), K/V are strided views of it. Block 0 is a zero "null" block; each row gets distinct shuffled blocks for
    the tokens it can attend (sliding: only blocks overlapping the last ``window`` tokens; older entries -> block 0,
    like vLLM's freed sliding blocks). Returns {"sliding": (k, v, bt), "full": (k, v, bt), "pages": {...}}."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    out, pages = {}, {}
    for typ, bs, kvh, hd in (("sliding", bs_s, arch.kvh_s, arch.hd_s), ("full", bs_f, arch.kvh_f, arch.hd_f)):
        need, spans = [], []
        for L in ctx_lens:
            lo = max(0, L - arch.window) if typ == "sliding" else 0
            b0, b1 = lo // bs, -(-L // bs)
            spans.append((b0, b1))
            need.append(b1 - b0)
        nb = 1 + sum(need)
        perm = (torch.randperm(nb - 1, generator=g) + 1).tolist()
        maxb = max(-(-L // bs) for L in ctx_lens)
        bt = torch.zeros((len(ctx_lens), maxb), dtype=torch.int32)
        p = 0
        for r, (b0, b1) in enumerate(spans):
            bt[r, b0:b1] = torch.tensor(perm[p:p + b1 - b0], dtype=torch.int32)
            p += b1 - b0
        page = torch.empty((nb, bs, kvh, 2 * hd), dtype=BF16)
        page[..., :hd] = (torch.randn(nb, bs, kvh, hd, generator=g) * k_std).to(BF16)
        page[..., hd:] = torch.randn(nb, bs, kvh, hd, generator=g).to(BF16)
        page[0] = 0
        page = page.to(device)
        pages[typ] = page
        out[typ] = (page[..., :hd], page[..., hd:], bt.to(device))
    out["pages"] = pages
    return out


# ---------------------------------------------------------------------------------------------------- comparisons
def errs(got, ref) -> dict:
    d = (got.float() - ref.float()).abs()
    rmax = ref.float().abs().max().clamp_min(1e-12)
    return {"max_abs": float(d.max()), "rel_max": float(d.max() / rmax),
            "rel_fro": float((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12))}


def byte_count(arch: Arch = ARCH, M: int = 1, ctx: int = 1024, grid: int = 188, kc: int = 4, head_k: int | None = None,
               sliding_reads: int = 1) -> dict:
    """DRAM bytes one pass must read/write (lower bound: every byte once). head_k: rescored rows per request (the
    patch: 32); default grid * kc (the megakernel). sliding_reads: how many of the 3 sliding layers' reads of the
    shared target cache miss L2 (1 = only the first, 3 = all)."""
    H, E, NQ, I, V = arch.hidden, arch.backbone, arch.n_heads, arch.inter, arch.vocab
    lin = [(H, 2 * E), (E, H)]
    for l in range(arch.n_layers):
        hd = arch.hd(l)
        lin += [(NQ * hd, H), (H, NQ * hd), (2 * I, H), (H, I)]
    w8 = sum(n * k for n, k in lin)
    scales = 4 * sum(n for n, _ in lin)
    norms = 2 * (sum(4 * H + arch.hd(l) for l in range(arch.n_layers)) + H)
    head_q = V * H // 2 + (H // 128) * V * 2
    rescore = M * (grid * kc if head_k is None else head_k) * H * 2
    win = min(ctx, arch.window)
    kv_s = M * win * arch.kvh_s * arch.hd_s * 2 * 2 * sliding_reads
    kv_f = M * ctx * arch.kvh_f * arch.hd_f * 2 * 2
    io = M * (E * 2 + E * 2 + E * 2 + H * 2 + 8)        # embedding row + h_in in, bb + dh + token out
    tot = w8 + scales + norms + head_q + rescore + kv_s + kv_f + io
    return {"fp8_weights": w8, "scales": scales, "norms": norms, "head_int4": head_q, "rescore_bf16": rescore,
            "kv_sliding": kv_s, "kv_full": kv_f, "io": io, "total": tot}


def floor_us(nbytes: float, tbs: float = 1.46) -> float:
    return nbytes / (tbs * 1e12) * 1e6


def _selfcheck_small():  # pragma: no cover - quick manual smoke
    arch = Arch(hidden=128, backbone=96, n_heads=4, hd_s=32, hd_f=64, kvh_s=2, kvh_f=1, inter=256, vocab=1024,
                window=16, suppress=(5,))
    w = synthetic_weights(arch)
    kv = make_kv(arch, [40], bs_s=16, bs_f=16)
    rope = rope_caches(arch, 64)
    out = draft_pass(w, torch.tensor([3]), torch.randn(1, arch.backbone).to(BF16), torch.tensor([39]),
                     torch.tensor([40]), kv, rope, arch)
    return {k: (v.shape if v is not None else None) for k, v in out.items()}


if __name__ == "__main__":  # pragma: no cover
    print(_selfcheck_small(), math.pi)
