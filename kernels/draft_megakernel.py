"""Persistent "megakernel": one whole Gemma 4 12B MTP draft pass in ONE launch (prototype; D-104/D-105/D-106 follow-up).

Phase 1 = standalone prototype + bench (kernels/draft_megakernel_bench.py); NOT wired into vLLM. Ground truth:
kernels/draft_megakernel_ref.py (what one pass computes in vLLM v0.33.0, verified against the tag's sources; read its
docstring for the model facts). Importable without Triton/CUDA (host plan, weight packing and byte floor are pure
Python and CPU-tested in tests/test_draft_megakernel.py); only ``DraftMegakernel.launch`` needs a GPU.

Why: one draft pass at batch 1 is ~406 us as ~45 launches (D-104), each near its own limit (D-105, D-106); what is
left is launch/tail cost, tiny elementwise kernels and per-kernel ramp-up. A persistent kernel keeps every SM busy
across the whole pass and lets the weight stream run ahead of the math (L2 prefetch, below).

-------------------------------------------------------------------------------------------------- design (v1)
Grid = G co-resident CTAs (default: one per SM, 188 on the RTX PRO 6000; 8 warps). Phases are separated by a
software grid barrier (one int32 counter, release-add on arrival, volatile spin + acquire on exit, target = phase
index x G; the LAST CTA to finish the pass resets every counter, so the next launch / CUDA-graph replay starts at
zero). 22 phases, 21 grid barriers per pass:

  0  pre      x = [embed_target(tok) * 62.0 | h_in] built inside the K loop (no concat buffer);
              pre_projection [1024, 7680] split-K -> fp32 partials PART[s, m, n] (scale applied)        | barrier 1
  per layer l (0-2 sliding hd 256 / 8 KV heads / window 1024; 3 full hd 512 / 1 KV head):
  Q   every CTA redundantly sums the previous partials for the whole [M, 1024] vector (deterministic fixed
      order -> bitwise identical copies), applies post-FF norm + residual + layer_scalar (l > 0), keeps the
      residual in a per-CTA scratch row, input_layernorm -> per-CTA BF16 activation scratch XS;
      q_proj tiles (FP8 weights, BF16 x, fp32 acc, per-channel scale) -> QB BF16                        | barrier
  ATT attention items (row, kv head, KV segment): q_norm + RoPE recomputed per item from QB (cheap),
      flash-decoding over the segment's tokens of the TARGET's paged KV (per-token block-table gather),
      partial (m, l, acc) -> AML/AACC, release-increment a per-(layer, row, kv head) counter. Then combine
      items (row, q head, 64-dim chunk), handed out from the top CTA down, spin (acquire) until all segments
      of their KV head arrived and write the normalised output to OB. No grid barrier between the two:
      every CTA finishes its attention items before it waits, so all producers always run.             | barrier
  O   o_proj split-K -> partials                                                                         | barrier
  GU  sum partials, post-attn norm + residual, pre-FF norm -> XS; gate_up tiles: gate rows j and up rows
      I + j of the same tile, BF16-rounded, GELU_tanh(gate) * up -> AB BF16 [M, 8192]                   | barrier
  D   down split-K -> partials                                                                           | barrier
  21  final: sum partials, post-FF norm + residual + scalar, final norm -> dh (output DH, and XS for the
      head); post_projection tiles -> bb (written IN PLACE over h_in: it is the next pass's input, and h_in
      was last read in phase 0); head: every CTA scans INT4 vocab tiles t = pid, pid + G, ... (same math as
      mtp_draft_head_q's scan: fp16 h, dot per 64-row nibble half, per-group fp16 scale), keeps the top 2
      per tile and its running top KC (default 4) over its tiles, rescores its KC candidates EXACTLY (BF16
      head rows, fp32 dot, BF16 round) and writes its best (score, id) per row; the last CTA to arrive
      (acq_rel done-counter) reduces the G winners -> token (ties -> lowest id), written IN PLACE over tok.

  The head differs from the patch's (top 32 of all tile candidates by INT4 score, then rescore 32): here the
  union of every CTA's top KC (G * KC = 752 rows per request at KC 4) is rescored. The BF16 argmax is missed
  only if its INT4 score is not in the top KC of its CTA's ~1394 rows (vs not in the global top 32 for the
  patch). Rescoring 752 rows reads 1.5 MB per request (1 us). ``draft_megakernel_ref.head_megakernel`` is the
  exact torch twin (same tile -> CTA assignment).

Prefetch (cfg.prefetch, default 1 = ``cp.async.bulk.prefetch.L2``; 2 = per-line ``prefetch.global.L2``; 0 off):
weights and KV do not depend on activations, so at the START of each phase every CTA issues L2 prefetches for
its 1/G share of the NEXT phase's weight block (contiguous in the packed buffer) - and in the Q phase for the
KV pages its row's attention will read - so the DRAM stream keeps running through barriers, norms and attention
math, and phase loads hit L2 (128 MB on GB202; a phase is <= 16 MB of weights). The head prefetches HEAD_PF
tiles ahead of its scan; PF_NEXT prefetches the NEXT pass's pre_projection + layer-0 q_proj after the scan (the
12-pass loop re-reads them first).

Memory ordering: cross-CTA data (partials, QB, OB, AB, attention partials, head winners) is always read with
``.cg`` (L2) loads after an acquire; writers do ``debug_barrier`` (bar.sync) + one release atomic, as
w8a16_gemv's split-K fix-up and draft_mlp_fused's "single" mode (both ran on sm_120). Per-CTA scratch (XS,
residual) is only read by the CTA that wrote it.

-------------------------------------------------------------------------------------------- byte floor / pass
FP8 linear weights 154,402,816 B (+ 396,288 B scales, 36 KB norms); INT4 head 134,217,728 + 4,194,304 B scales;
exact rescore G * KC * 2 KB = 1,540,096 B per request (patch: 64 KB); target KV per request: sliding window
1024 x 8 heads x 256 x (K, V) x 2 B = 8,388,608 B (the 3 sliding layers read the SAME target layer-46 cache:
counted once; L2 likely serves the 2nd/3rd read), full ctx x 2048 B (1 K: 2,097,152; 8 K: 16,777,216); I/O
~31 KB per request. At 1.46 TB/s (measured copy bandwidth):
    M 1, ctx 1024: 305.3 MB -> 209 us        M 1, ctx 8192: 320.0 MB -> 219 us
    M 4, ctx 1024: 341.5 MB -> 234 us        M 4, ctx 8192: 400.2 MB -> 274 us
    (the composition's own floor is 1-4 us lower: it rescores 32 rows per request instead of G * KC)
(``byte_floor`` computes these; with all three sliding reads missing L2: +16.8 MB x M.)
Expected: floor + ~1 us of barrier/skew per barrier that prefetch does not hide (21 x ~1-2 us) + phase
imbalance -> ~250-280 us at M 1 if the prefetch overlap works, ~300+ if it does not (first measurement decides).

Risks (CPU-only authoring; nothing here has run on a GPU yet):
  * Deadlock if not all G CTAs are co-resident (G > SMs, a concurrent kernel on another stream, MPS). Every spin
    is bounded by ``max_spin`` iterations and then sets CNT[2] (the bench checks it) instead of hanging forever.
  * One kernel = one register allocation: the max over all phases (attention [16, 256] tiles, CUDA-core GEMV
    accumulators [MP, BN, BK]) sets it for every phase; spills show in ``info()`` (n_regs, n_spills, shared).
  * Shared memory is the max over phases of the dot operand buffers (attention + head scan); must stay <= 99 KB.
  * Triton compile time of a ~1 k-line kernel (minutes?); one compile per (M bucket, config).
  * Prefetch PTX via inline asm (cp.async.bulk.prefetch needs sm_90+); if it does not compile, prefetch=2 or 0.
  * Numerics: same rounding points as the reference; accumulation order differs from cuBLAS/W8A16 split-K, so
    hidden states differ at BF16-ulp level and rare near-tie draft tokens can flip.

Iteration notes (fill in as GPU results arrive):
  v1 (this): see bench JSON ``mk_info`` (regs/spills/smem) and ``phase_us`` (cfg timing=1) for where time goes;
  ``barriers_only`` (work=0) is the pure sync cost; ``no_prefetch`` shows what the L2 run-ahead buys. Knobs
  (MKConfig, bench --configs): prefetch 0/1/2, head_pf, tile_s/tile_f, kc, bns, max_split, nseg_s/nseg_f,
  dot, warps, stages. Fallbacks if v1 cannot be made fast: fine-grained dataflow counters instead of grid
  barriers (Q->ATT, ATT->O), or a few persistent kernels (one per layer + head) - still ~10x fewer launches.
"""

from __future__ import annotations

import functools
import math
from dataclasses import asdict, dataclass, fields

try:
    import torch
except Exception:  # noqa: BLE001
    torch = None

try:
    import triton
    import triton.language as tl
    TRITON_ERR = None
except Exception as _e:  # noqa: BLE001
    triton = tl = None
    TRITON_ERR = repr(_e)[:300]

BIG = 1 << 30
NPH = 24                    # timing slots per CTA: 0 start, 1..21 barrier exits, 23 end
N_BARRIERS = 21
PHASES = ["pre"] + [f"{p}{l}" for l in range(4) for p in ("q", "att", "o", "gu", "down")] + ["post_head"]
TBS = 1.46                  # measured copy bandwidth, TB/s (D-104)


@dataclass(frozen=True)
class Dims:
    """Shapes the kernel is specialised for (google/gemma-4-12B-it-assistant + target KV layout)."""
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
    n_sliding: int = 3      # layers 0..n_sliding-1 sliding, then ONE full layer (the kernel hard-codes this)
    eps: float = 1e-6
    suppress: tuple = (258883, 258882)

    @property
    def hds(self) -> tuple:
        return (self.hd_s,) * self.n_sliding + (self.hd_f,)


DIMS = Dims()


@dataclass
class MKConfig:
    warps: int = 8
    stages: int = 1
    bk: int = 256           # K step of every GEMV (divides 1024, 3840, 4096, 8192)
    dot: bool = False       # GEMVs via tl.dot with rows padded to 16 (M <= 16); else CUDA-core FMAs (M <= 4)
    tile_s: int = 32        # KV tokens per attention step, sliding layers (hd 256)
    tile_f: int = 16        # full layer (hd 512)
    dc: int = 64            # combine chunk (head dims per combine item)
    kc: int = 4             # head: candidates kept per CTA, all rescored exactly
    prefetch: int = 1       # 0 off, 1 cp.async.bulk.prefetch.L2, 2 prefetch.global.L2 per 128 B line
    head_pf: int = 1        # head scan: prefetch distance in tiles (x G)
    pf_next: bool = True    # after the head scan: prefetch the next pass's pre_projection + layer-0 q_proj
    ctas: int = 0           # grid size; 0 = number of SMs
    timing: bool = False    # %globaltimer stamps per CTA at every barrier (TIMES buffer)
    work: bool = True       # False: barriers only (measures pure synchronisation cost)
    max_spin: int = 1 << 22
    bns: tuple = (16, 32)   # GEMV tile rows tried by the planner
    max_split: int = 8
    nseg_s: int = 0         # attention KV segments per (row, kv head); 0 = auto (fill the grid)
    nseg_f: int = 0

    @classmethod
    def parse(cls, s: str) -> "MKConfig":
        """"k=v,k=v" (bools 0/1, bns as 16/32)."""
        c = cls()
        if not s:
            return c
        types = {f.name: f.type for f in fields(cls)}
        for kv in s.split(","):
            if not kv.strip():
                continue
            k, v = kv.split("=", 1)
            k = k.strip()
            if k not in types:
                raise ValueError(f"unknown megakernel config key {k!r}")
            cur = getattr(c, k)
            if isinstance(cur, bool):
                val = v.strip().lower() in ("1", "true", "yes", "on")
            elif isinstance(cur, tuple):
                val = tuple(int(x) for x in v.split("/") if x)
            else:
                val = type(cur)(v)
            setattr(c, k, val)
        return c

    def as_dict(self) -> dict:
        return asdict(self)


def next_pow2(x: int) -> int:
    return 1 << max(0, int(x) - 1).bit_length()


# ------------------------------------------------------------------------------------------------ weight layout
def layer_sub_offsets(hd: int, d: Dims = DIMS) -> dict:
    """Element offsets inside one packed layer (the kernel uses the same formula): FP8 weights q|o|gu|d,
    fp32 scales q|o|gu|d, BF16 norms in_ln|post_attn_ln|pre_ff_ln|post_ff_ln|q_norm."""
    H, NQ, I = d.hidden, d.n_heads, d.inter
    w = {"q": 0, "o": NQ * hd * H, "gu": 2 * NQ * hd * H, "d": 2 * NQ * hd * H + 2 * I * H,
         "size": 2 * NQ * hd * H + 3 * I * H}
    s = {"q": 0, "o": NQ * hd, "gu": NQ * hd + H, "d": NQ * hd + H + 2 * I, "size": NQ * hd + 2 * H + 2 * I}
    n = {"in_ln": 0, "post_attn_ln": H, "pre_ff_ln": 2 * H, "post_ff_ln": 3 * H, "q_norm": 4 * H, "size": 4 * H + hd}
    return {"w": w, "s": s, "n": n}


def weight_layout(d: Dims = DIMS) -> dict:
    """Offsets (elements) of every block in the three packed buffers: W8 (fp8), WSC (fp32), NW (bf16)."""
    H, E = d.hidden, d.backbone
    lay = {"pre": (0, 0), "layers": []}
    w, s, n = H * 2 * E, H, 0
    for hd in d.hds:
        sub = layer_sub_offsets(hd, d)
        lay["layers"].append({"w": w, "s": s, "n": n, "hd": hd})
        w += sub["w"]["size"]
        s += sub["s"]["size"]
        n += sub["n"]["size"]
    lay["post"] = (w, s)
    w += E * H
    s += E
    lay["final_norm"] = n
    n += H
    lay.update({"w_total": w, "s_total": s, "n_total": n})
    return lay


def pack_weights(wq: dict, d: Dims = DIMS, device=None) -> dict:
    """wq: draft_megakernel_ref.quantize_weights output ((q, s) FP8 pairs for every linear). Returns flat W8 (fp8),
    WSC (fp32), NW (bf16) and LSC (fp32 layer scalars)."""
    lay = weight_layout(d)
    dev = device if device is not None else wq["pre"][0].device
    W8 = torch.empty(lay["w_total"], dtype=torch.float8_e4m3fn, device=dev)
    WSC = torch.empty(lay["s_total"], dtype=torch.float32, device=dev)
    NW = torch.empty(lay["n_total"], dtype=torch.bfloat16, device=dev)

    def put(wo, so, pair):
        q, s = pair
        W8[wo:wo + q.numel()].copy_(q.reshape(-1).to(dev))
        WSC[so:so + s.numel()].copy_(s.reshape(-1).float().to(dev))

    put(0, 0, wq["pre"])
    for L, lw in zip(lay["layers"], wq["layers"]):
        sub = layer_sub_offsets(L["hd"], d)
        for k in ("q", "o", "gu", "d"):
            put(L["w"] + sub["w"][k], L["s"] + sub["s"][k], lw[k])
        for k in ("in_ln", "post_attn_ln", "pre_ff_ln", "post_ff_ln", "q_norm"):
            t = lw[k].reshape(-1)
            NW[L["n"] + sub["n"][k]:L["n"] + sub["n"][k] + t.numel()].copy_(t.to(dev, torch.bfloat16))
    put(lay["post"][0], lay["post"][1], wq["post"])
    t = wq["final_norm"].reshape(-1)
    NW[lay["final_norm"]:lay["final_norm"] + t.numel()].copy_(t.to(dev, torch.bfloat16))
    LSC = torch.tensor([float(lw["scalar"]) for lw in wq["layers"]], dtype=torch.float32, device=dev)
    return {"W8": W8, "WSC": WSC, "NW": NW, "LSC": LSC, "layout": lay}


def head_scales_tiled(s, block_n: int = 128):
    """[G8, V] fp16 INT4 group scales -> tile-major [V / 128 + 1, G8, 128] (each vocab tile's scales contiguous; one
    zero tile of padding so the kernel's 4 KiB scale prefetch of the last tile stays in bounds)."""
    g8, v = s.shape
    t = s.view(g8, v // block_n, block_n).permute(1, 0, 2)
    return torch.cat([t, torch.zeros_like(t[:1])], 0).contiguous()


# -------------------------------------------------------------------------------------------------- launch plan
def gemv_plan(n: int, k: int, G: int, bk: int, bns=(16, 32), max_split: int = 8, pair: bool = False,
              direct: bool = False, m: int = 1) -> dict:
    """Tile rows BN and split-K for one GEMV on G CTAs (items = N/BN x split, handed out round robin): minimise the
    max weight bytes per CTA (rounds x bytes per item) plus a third of the fp32 partial bytes every CTA re-reads
    from L2 in the next phase (split x m x n x 4), then fewer splits, then larger BN. direct: split 1 (the output is
    written directly, no partials). pair: gate_up (each item reads BN gate + BN up rows)."""
    nkb = k // bk
    if k % bk:
        raise ValueError(f"K={k} not a multiple of BK={bk}")
    best = None
    for bn in bns:
        if n % bn:
            continue
        nt = n // bn
        for s in ([1] if direct else range(1, max_split + 1)):
            kbps = -(-nkb // s)
            se = -(-nkb // kbps)
            items = nt * se
            rounds = -(-items // G)
            cost = rounds * bn * kbps * bk * (2 if pair else 1)
            key = (cost + (0 if direct else se * m * n * 4 // 3), se, -bn)
            if best is None or key < best[0]:
                best = (key, {"bn": bn, "split": se, "kbps": kbps, "nkb": nkb, "nt": nt, "items": items,
                              "rounds": rounds, "max_bytes_per_cta": cost,
                              "ideal_bytes_per_cta": -(-n * k * (2 if pair else 1) // G)})
    if best is None:
        raise ValueError(f"no BN in {bns} divides N={n}")
    return best[1]


@functools.lru_cache(maxsize=256)
def _plan_cached(M: int, G: int, cfg_key: tuple, d: Dims) -> dict:
    cfg = MKConfig(**dict(cfg_key))
    if not 1 <= M <= (16 if cfg.dot else 4):
        raise ValueError(f"M={M} unsupported (dot={cfg.dot}: max {16 if cfg.dot else 4})")
    H, E, NQ, I = d.hidden, d.backbone, d.n_heads, d.inter
    MR = next_pow2(M)
    MP = 16 if cfg.dot else MR
    bk = cfg.bk
    if cfg.dot:
        bns = tuple(b for b in cfg.bns if b >= 16)
    else:
        bns = tuple(b for b in cfg.bns if MP * b * bk <= 16384) or (8,)
    gp = dict(G=G, bk=bk, bns=bns, max_split=cfg.max_split, m=M)
    g = {"pre": gemv_plan(H, 2 * E, **gp), "q_s": gemv_plan(NQ * d.hd_s, H, direct=True, **gp),
         "q_f": gemv_plan(NQ * d.hd_f, H, direct=True, **gp), "o_s": gemv_plan(H, NQ * d.hd_s, **gp),
         "o_f": gemv_plan(H, NQ * d.hd_f, **gp), "gu": gemv_plan(I, H, pair=True, direct=True, **gp),
         "d": gemv_plan(H, I, **gp), "post": gemv_plan(E, H, direct=True, **gp)}
    if E % bk or (2 * E) % bk:
        raise ValueError("BK must divide the backbone width (pre_projection source switch)")
    nseg_s = cfg.nseg_s or max(1, min(64, G // (M * d.kvh_s)))
    nseg_f = cfg.nseg_f or max(1, min(256, G // (M * d.kvh_f)))
    if d.n_heads // d.kvh_s > 16 or d.n_heads // d.kvh_f > 16:
        raise ValueError("q heads per KV head must be <= 16 (attention tile rows)")
    lay = weight_layout(d)
    L0, L3 = lay["layers"][0], lay["layers"][d.n_sliding]
    lsz_s = layer_sub_offsets(d.hd_s, d)
    kcp = next_pow2(max(cfg.kc, 2))
    ce = dict(
        H=H, E=E, NQ=NQ, I=I, V=d.vocab, WIN=d.window, HD_S=d.hd_s, HD_F=d.hd_f, KVH_S=d.kvh_s, KVH_F=d.kvh_f,
        OFF_L0=L0["w"], LSZ_S=lsz_s["w"]["size"], OFF_L3=L3["w"], OFF_POST=lay["post"][0],
        SOFF_L0=L0["s"], SLSZ_S=lsz_s["s"]["size"], SOFF_L3=L3["s"], SOFF_POST=lay["post"][1],
        NLSZ_S=lsz_s["n"]["size"], NOFF_L3=L3["n"], NOFF_FIN=lay["final_norm"],
        MP=MP, MR=MR, DOT=bool(cfg.dot), BK=bk,
        BN_PRE=g["pre"]["bn"], S_PRE=g["pre"]["split"], KB_PRE=g["pre"]["kbps"],
        BN_QS=g["q_s"]["bn"], BN_QF=g["q_f"]["bn"],
        BN_OS=g["o_s"]["bn"], S_OS=g["o_s"]["split"], KB_OS=g["o_s"]["kbps"],
        BN_OF=g["o_f"]["bn"], S_OF=g["o_f"]["split"], KB_OF=g["o_f"]["kbps"],
        BN_GU=g["gu"]["bn"], BN_D=g["d"]["bn"], S_D=g["d"]["split"], KB_D=g["d"]["kbps"], BN_POST=g["post"]["bn"],
        QP=16, QPK_S=NQ // d.kvh_s, QPK_F=NQ // d.kvh_f, TILE_S=cfg.tile_s, TILE_F=cfg.tile_f,
        NSP_S=next_pow2(nseg_s), NSP_F=next_pow2(nseg_f), DC=cfg.dc,
        KC=cfg.kc, KCP=kcp, GP=next_pow2(G), SUP0=(list(d.suppress) + [-1, -1])[0],
        SUP1=(list(d.suppress) + [-1, -1])[1], PREFETCH=int(cfg.prefetch), HEAD_PF=cfg.head_pf,
        PF_NEXT=bool(cfg.pf_next), PF_NEXT_BYTES=H * 2 * E + NQ * d.hd_s * H,
        TIMING=bool(cfg.timing), WORK=bool(cfg.work), NPH=NPH)
    max_split = max(g["pre"]["split"], g["o_s"]["split"], g["o_f"]["split"], g["d"]["split"])
    hdmax = max(d.hd_s, d.hd_f)
    sizes = {"part": max_split * M * H, "xs": G * 16 * H, "resc": G * 16 * H, "qb": M * NQ * hdmax,
             "ob": M * NQ * hdmax, "ab": M * I, "aml": M * NQ * max(nseg_s, nseg_f) * 2,
             "aacc": M * NQ * max(nseg_s * d.hd_s, nseg_f * d.hd_f), "acnt": 4 * M * 8, "hcv": M * G, "cnt": 8,
             "times": 2 * G * NPH}
    n_att_s, n_att_f = M * d.kvh_s * nseg_s, M * d.kvh_f * nseg_f
    return {"M": M, "G": G, "nseg_s": nseg_s, "nseg_f": nseg_f, "gemv": g, "constexpr": ce, "sizes": sizes,
            "barriers": N_BARRIERS, "phases": PHASES,
            "attn_items": {"sliding": n_att_s, "full": n_att_f},
            "combine_items": {"sliding": M * NQ * (d.hd_s // cfg.dc), "full": M * NQ * (d.hd_f // cfg.dc)},
            "head_tiles_per_cta_max": -(-(d.vocab // 128) // G)}


def plan_launch(M: int, G: int, cfg: MKConfig | None = None, d: Dims = DIMS) -> dict:
    cfg = cfg or MKConfig()
    return _plan_cached(M, G, tuple(sorted(cfg.as_dict().items())), d)


def byte_floor(M: int, ctx: int, G: int = 188, kc: int = 4, d: Dims = DIMS, tbs: float = TBS,
               head_k: int | None = None, sliding_reads: int = 1) -> dict:
    """DRAM bytes per pass (each byte once) and the time at ``tbs`` TB/s. head_k: rows rescored per request (32 for
    the patch's head; default G * kc for the megakernel's)."""
    H, E, NQ, I, V = d.hidden, d.backbone, d.n_heads, d.inter, d.vocab
    lin = [(H, 2 * E), (E, H)]
    for hd in d.hds:
        lin += [(NQ * hd, H), (H, NQ * hd), (2 * I, H), (H, I)]
    b = {"fp8_weights": sum(n * k for n, k in lin), "scales": 4 * sum(n for n, _ in lin),
         "norms": 2 * (sum(4 * H + hd for hd in d.hds) + H),
         "head_int4": V * H // 2 + (H // 128) * V * 2,
         "rescore_bf16": M * (G * kc if head_k is None else head_k) * H * 2,
         "kv_sliding": M * min(ctx, d.window) * d.kvh_s * d.hd_s * 4 * sliding_reads,
         "kv_full": M * ctx * d.kvh_f * d.hd_f * 4,
         "io": M * (3 * E * 2 + H * 2 + 8)}
    b["total"] = sum(b.values())
    b["floor_us"] = b["total"] / (tbs * 1e12) * 1e6
    return b


# --------------------------------------------------------------------------------------------------------- kernel
if triton is not None:
    @triton.jit
    def _rnd(x):
        return x.to(tl.bfloat16).to(tl.float32)

    @triton.jit
    def _stamp(TIMES, idx, TIMING: tl.constexpr):
        if TIMING:
            z = tl.zeros([1], dtype=tl.int32)
            t = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [z], dtype=tl.int64, is_pure=False,
                                          pack=1)
            tl.store(TIMES + idx + tl.arange(0, 1), t)

    @triton.jit
    def _grid_sync(CNT, target, max_spin, TIMES, slot_arr, slot_exit, TIMING: tl.constexpr):
        """Arrive (release) on CNT[0] and wait until it reaches ``target`` (= barrier index x G)."""
        tl.debug_barrier()
        _stamp(TIMES, slot_arr, TIMING)
        tl.atomic_add(CNT, 1, sem="release", scope="gpu")
        spins = 0
        while (tl.load(CNT, volatile=True) < target) & (spins < max_spin):
            spins += 1
        tl.atomic_add(CNT, 0, sem="acquire", scope="gpu")
        if spins >= max_spin:
            tl.atomic_max(CNT + 2, 1)
        tl.debug_barrier()
        _stamp(TIMES, slot_exit, TIMING)

    @triton.jit
    def _wait_geq(ptr, target, max_spin, CNT):
        spins = 0
        while (tl.load(ptr, volatile=True) < target) & (spins < max_spin):
            spins += 1
        tl.atomic_add(ptr, 0, sem="acquire", scope="gpu")
        if spins >= max_spin:
            tl.atomic_max(CNT + 2, 2)
        tl.debug_barrier()

    @triton.jit
    def _pf_span(base, start, nbytes, ESZ: tl.constexpr, MODE: tl.constexpr):
        """L2-prefetch base[start : start + nbytes / ESZ] (elements), split into 256 pieces (one per thread at 8
        warps: no replicated instructions). nbytes must be a multiple of 4096 (pieces of 16 B multiples)."""
        piece = nbytes // 256
        i = tl.arange(0, 256)
        p = base + start + (i * (piece // ESZ)).to(tl.int64)
        if MODE == 1:     # asm strings are literals: jit globals must be constexpr
            nb = (tl.zeros([256], dtype=tl.int32) + piece).to(tl.int32)
            tl.inline_asm_elementwise("cp.async.bulk.prefetch.L2.global [$1], $2;\n\tmov.u32 $0, 0;", "=r,l,r",
                                      [p, nb], dtype=tl.int32, is_pure=False, pack=1)
        if MODE == 2:
            for c in range(0, piece, 128):
                tl.inline_asm_elementwise("prefetch.global.L2::evict_last [$1];\n\tmov.u32 $0, 0;", "=r,l",
                                          [p + c // ESZ], dtype=tl.int32, is_pure=False, pack=1)

    @triton.jit
    def _pf_split(base, off, nbytes, pid, G, MODE: tl.constexpr):
        """This CTA's 1/G share (4 KiB granules) of the byte range base[off : off + nbytes]."""
        share = tl.cdiv(tl.cdiv(nbytes, G), 4096) * 4096
        start = pid * share
        n = tl.minimum(share, nbytes - start)
        if n > 0:
            _pf_span(base, off + start, n, 1, MODE)

    @triton.jit
    def _pf_kv(KC, BT, sbt, sb, SEQ, M, pid, G, WIN: tl.constexpr, BS: tl.constexpr, MODE: tl.constexpr):
        """Whole KV pages (sb elements = every head's K and V of one block) of the blocks each row attends to."""
        for r in range(0, M):
            L = tl.load(SEQ + r)
            if WIN > 0:
                lo = tl.maximum(L - WIN, 0)
            else:
                lo = L * 0
            b0 = lo // BS
            b1 = tl.cdiv(L, BS)
            for j in range(b0 + (pid + r * 47) % G, b1, G):
                blk = tl.load(BT + r * sbt + j)
                _pf_span(KC, blk.to(tl.int64) * sb, sb * 2, 2, MODE)

    @triton.jit
    def _xload(XR1, XR2, KSPLIT, xscale, mrow, k, rk, CG: tl.constexpr, TWO: tl.constexpr):
        if TWO:
            first = k < KSPLIT
            xp = tl.where(first, XR1[:, None] + (k + rk)[None, :], XR2[:, None] + (k - KSPLIT + rk)[None, :])
            x = tl.load(xp, mask=mrow[:, None], other=0.0)
            sc = tl.where(first, xscale, 1.0)
            x = (x.to(tl.float32) * sc).to(tl.bfloat16)
        else:
            xp = XR1[:, None] + (k + rk)[None, :]
            if CG:
                x = tl.load(xp, mask=mrow[:, None], other=0.0, cache_modifier=".cg")
            else:
                x = tl.load(xp, mask=mrow[:, None], other=0.0)
        return x

    @triton.jit
    def _gemv(XR1, XR2, KSPLIT, xscale, mrow, W, LDW: tl.constexpr, n0, kb0, kb1,
              MP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, DOT: tl.constexpr, CG: tl.constexpr,
              TWO: tl.constexpr):
        """fp32 [MP, BN] = x[:, kb0*BK : kb1*BK] @ q[n0 : n0+BN, same K]^T (unscaled). XR1/XR2: [MP] row pointers."""
        rk = tl.arange(0, BK)
        rn = n0 + tl.arange(0, BN)
        wrow = W + rn.to(tl.int64)[:, None] * LDW
        if DOT:
            acc = tl.zeros((MP, BN), dtype=tl.float32)
            for kb in range(kb0, kb1):
                k = kb * BK
                x = _xload(XR1, XR2, KSPLIT, xscale, mrow, k, rk, CG, TWO)
                w = tl.load(wrow + (k + rk)[None, :])
                acc = tl.dot(x.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)), acc)   # e4m3 -> bf16 exact
        else:
            acc3 = tl.zeros((MP, BN, BK), dtype=tl.float32)
            for kb in range(kb0, kb1):
                k = kb * BK
                x = _xload(XR1, XR2, KSPLIT, xscale, mrow, k, rk, CG, TWO)
                w = tl.load(wrow + (k + rk)[None, :])
                acc3 += x.to(tl.float32)[:, None, :] * w.to(tl.float32)[None, :, :]
            acc = tl.sum(acc3, axis=2)
        return acc

    @triton.jit
    def _ph_partial(XR1, XR2, KSPLIT, xscale, mrow, W, S, LDW: tl.constexpr, PART, M, NOUT: tl.constexpr, pid, G,
                    NT: tl.constexpr, SPLIT: tl.constexpr, KBPS: tl.constexpr, NKB: tl.constexpr,
                    MP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, DOT: tl.constexpr, CG: tl.constexpr,
                    TWO: tl.constexpr):
        """Split-K GEMV items -> scaled fp32 partials PART[split, m, n] (summed by every CTA in the next phase)."""
        rows = tl.arange(0, MP)
        for it in range(pid, NT * SPLIT, G):
            nt = it % NT
            ks = it // NT
            kb0 = ks * KBPS
            kb1 = tl.minimum(kb0 + KBPS, NKB)
            acc = _gemv(XR1, XR2, KSPLIT, xscale, mrow, W, LDW, nt * BN, kb0, kb1, MP, BN, BK, DOT, CG, TWO)
            rn = nt * BN + tl.arange(0, BN)
            s = tl.load(S + rn)
            tl.store(PART + (ks * M + rows[:, None]) * NOUT + rn[None, :], acc * s[None, :], mask=mrow[:, None])

    @triton.jit
    def _ph_direct(XR, mrow, W, S, OUT, pid, G, LDW: tl.constexpr, LDO: tl.constexpr, NT: tl.constexpr,
                   MP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, DOT: tl.constexpr):
        """Full-K GEMV tiles (x = this CTA's own scratch rows) -> BF16 OUT[m, n]."""
        rows = tl.arange(0, MP)
        for it in range(pid, NT, G):
            acc = _gemv(XR, XR, 0, 1.0, mrow, W, LDW, it * BN, 0, LDW // BK, MP, BN, BK, DOT, False, False)
            rn = it * BN + tl.arange(0, BN)
            s = tl.load(S + rn)
            tl.store(OUT + rows[:, None] * LDO + rn[None, :], (acc * s[None, :]).to(tl.bfloat16), mask=mrow[:, None])

    @triton.jit
    def _ph_gu(XR, mrow, W, S, AB, pid, G, I: tl.constexpr, K: tl.constexpr, NT: tl.constexpr,
               MP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, DOT: tl.constexpr):
        """gate_up tile = gate rows [n0, n0+BN) and up rows [I+n0, ...); BF16-rounded, GELU_tanh(g) * u -> AB."""
        rows = tl.arange(0, MP)
        for it in range(pid, NT, G):
            n0 = it * BN
            ag = _gemv(XR, XR, 0, 1.0, mrow, W, K, n0, 0, K // BK, MP, BN, BK, DOT, False, False)
            au = _gemv(XR, XR, 0, 1.0, mrow, W, K, I + n0, 0, K // BK, MP, BN, BK, DOT, False, False)
            rn = n0 + tl.arange(0, BN)
            g = _rnd(ag * tl.load(S + rn)[None, :])
            u = _rnd(au * tl.load(S + I + rn)[None, :])
            inner = 0.7978845608028654 * (g + 0.044715 * g * g * g)
            a = g * u / (1.0 + tl.exp(-2.0 * inner))         # gelu_tanh(g) * u == g * sigmoid(2 inner) * u
            tl.store(AB + rows[:, None] * I + rn[None, :], a.to(tl.bfloat16), mask=mrow[:, None])

    @triton.jit
    def _sum_part(PART, nsplit, M, MR: tl.constexpr, N: tl.constexpr):
        r = tl.arange(0, MR)
        c = tl.arange(0, N)
        msk = (r < M)[:, None]
        acc = tl.zeros((MR, N), dtype=tl.float32)
        for ks in range(0, nsplit):
            acc += tl.load(PART + (ks * M + r[:, None]) * N + c[None, :], mask=msk, other=0.0, cache_modifier=".cg")
        return _rnd(acc)

    @triton.jit
    def _rms(x, WN, eps, N: tl.constexpr):
        var = tl.sum(x * x, axis=1) / N
        y = _rnd(x * tl.rsqrt(var + eps)[:, None])
        w = tl.load(WN + tl.arange(0, N)).to(tl.float32)
        return _rnd(y * w[None, :])

    @triton.jit
    def _ld_rows(P, M, MR: tl.constexpr, N: tl.constexpr):
        r = tl.arange(0, MR)
        c = tl.arange(0, N)
        return tl.load(P + r[:, None] * N + c[None, :], mask=(r < M)[:, None], other=0.0).to(tl.float32)

    @triton.jit
    def _st_rows(P, x, M, MR: tl.constexpr, N: tl.constexpr):
        r = tl.arange(0, MR)
        c = tl.arange(0, N)
        tl.store(P + r[:, None] * N + c[None, :], x.to(tl.bfloat16), mask=(r < M)[:, None])

    @triton.jit
    def _ph_attn(QB, QNW, COS, KC, VC, BT, sb, st, sh, sbt, SEQ, POS, AML, AACC, ACNT, OB, CNT,
                 M, NSEG, eps, max_spin, pid, G,
                 NQ: tl.constexpr, HD: tl.constexpr, HALF: tl.constexpr, KVH: tl.constexpr, QPK: tl.constexpr,
                 QP: tl.constexpr, WIN: tl.constexpr, TILE: tl.constexpr, BS: tl.constexpr, NSP: tl.constexpr,
                 DC: tl.constexpr):
        """q_norm + RoPE + split-KV flash decoding over the target's paged cache, then the segment combine."""
        qi = tl.arange(0, QP)
        qmask = qi < QPK
        d2 = tl.arange(0, HALF)
        wq1 = tl.load(QNW + d2).to(tl.float32)
        wq2 = tl.load(QNW + HALF + d2).to(tl.float32)
        for it in range(pid, M * KVH * NSEG, G):
            s = it % NSEG
            g = (it // NSEG) % KVH
            r = it // (NSEG * KVH)
            L = tl.load(SEQ + r)
            P = tl.load(POS + r)
            if WIN > 0:
                lo = tl.maximum(L - WIN, 0)
            else:
                lo = L * 0
            per = tl.cdiv(tl.cdiv(L - lo, NSEG), TILE) * TILE
            t0 = lo + s * per
            t1 = tl.minimum(t0 + per, L)
            hh = g * QPK + qi
            qrow = QB + r * (NQ * HD) + hh * HD
            q1 = tl.load(qrow[:, None] + d2[None, :], mask=qmask[:, None], other=0.0,
                         cache_modifier=".cg").to(tl.float32)
            q2 = tl.load(qrow[:, None] + HALF + d2[None, :], mask=qmask[:, None], other=0.0,
                         cache_modifier=".cg").to(tl.float32)
            rs = tl.rsqrt((tl.sum(q1 * q1, axis=1) + tl.sum(q2 * q2, axis=1)) / HD + eps)
            q1 = _rnd(_rnd(q1 * rs[:, None]) * wq1[None, :])
            q2 = _rnd(_rnd(q2 * rs[:, None]) * wq2[None, :])
            cs = COS + P * HD
            cos = tl.load(cs + d2).to(tl.float32)
            sin = tl.load(cs + HALF + d2).to(tl.float32)
            qa = (q1 * cos[None, :] - q2 * sin[None, :]).to(tl.bfloat16)
            qb = (q2 * cos[None, :] + q1 * sin[None, :]).to(tl.bfloat16)
            m_i = tl.full([QP], float("-inf"), tl.float32)
            l_i = tl.zeros([QP], dtype=tl.float32)
            acc1 = tl.zeros([QP, HALF], dtype=tl.float32)
            acc2 = tl.zeros([QP, HALF], dtype=tl.float32)
            for t in range(t0, t1, TILE):
                tok = t + tl.arange(0, TILE)
                tm = tok < t1
                blk = tl.load(BT + r * sbt + tok // BS, mask=tm, other=0)
                off = blk.to(tl.int64) * sb + (tok % BS) * st + g * sh
                k1 = tl.load(KC + off[:, None] + d2[None, :], mask=tm[:, None], other=0.0)
                k2 = tl.load(KC + off[:, None] + HALF + d2[None, :], mask=tm[:, None], other=0.0)
                sc = tl.dot(qa, tl.trans(k1))
                sc = tl.dot(qb, tl.trans(k2), sc)                          # scale 1.0 (Gemma 4)
                sc = tl.where(tm[None, :], sc, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(sc, axis=1))
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(sc - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                v1 = tl.load(VC + off[:, None] + d2[None, :], mask=tm[:, None], other=0.0)
                v2 = tl.load(VC + off[:, None] + HALF + d2[None, :], mask=tm[:, None], other=0.0)
                pb = p.to(tl.bfloat16)
                acc1 = acc1 * alpha[:, None] + tl.dot(pb, v1)
                acc2 = acc2 * alpha[:, None] + tl.dot(pb, v2)
                m_i = m_new
            base = (r * NQ + hh) * NSEG + s
            tl.store(AML + base * 2, m_i, mask=qmask)
            tl.store(AML + base * 2 + 1, l_i, mask=qmask)
            tl.store(AACC + base[:, None] * HD + d2[None, :], acc1, mask=qmask[:, None])
            tl.store(AACC + base[:, None] * HD + HALF + d2[None, :], acc2, mask=qmask[:, None])
            tl.debug_barrier()
            tl.atomic_add(ACNT + r * 8 + g, 1, sem="release", scope="gpu")
        # combine: (row, q head, DC-dim chunk) items, from the top CTA down (low CTAs did the attention items)
        si = tl.arange(0, NSP)
        sm = si < NSEG
        for it in range(G - 1 - pid, M * NQ * (HD // DC), G):
            dc = it % (HD // DC)
            hq = (it // (HD // DC)) % NQ
            r = it // ((HD // DC) * NQ)
            _wait_geq(ACNT + r * 8 + hq // QPK, NSEG, max_spin, CNT)
            base = (r * NQ + hq) * NSEG
            mv = tl.load(AML + (base + si) * 2, mask=sm, other=float("-inf"), cache_modifier=".cg")
            lv = tl.load(AML + (base + si) * 2 + 1, mask=sm, other=0.0, cache_modifier=".cg")
            mx = tl.max(mv, axis=0)
            wv = tl.where(mv > float("-inf"), tl.exp(mv - mx), 0.0)
            den = tl.sum(wv * lv, axis=0)
            dd = dc * DC + tl.arange(0, DC)
            a = tl.load(AACC + (base + si)[:, None] * HD + dd[None, :], mask=sm[:, None], other=0.0,
                        cache_modifier=".cg")
            o = tl.sum(a * wv[:, None], axis=0) / den
            tl.store(OB + r * (NQ * HD) + hq * HD + dd, o.to(tl.bfloat16))

    @triton.jit
    def _ph_head(XS_me, HQ, HST, HB, HCV, HCI, M, pid, G, H: tl.constexpr, V: tl.constexpr, KC: tl.constexpr,
                 KCP: tl.constexpr, SUP0: tl.constexpr, SUP1: tl.constexpr, HEAD_PF: tl.constexpr,
                 PREFETCH: tl.constexpr):
        """INT4 scan of vocab tiles pid, pid+G, ... -> per-tile top 2 -> running top KC -> exact BF16 rescore of the
        KC candidates -> this CTA's best (score, id) per row in HCV/HCI[m, pid]."""
        hrow = tl.arange(0, 16)
        hm = hrow < M
        kk = tl.arange(0, 64)
        cols = tl.arange(0, 128)
        kcol = tl.arange(0, KCP)
        bv = tl.where(kcol[None, :] < KC, float("-inf"), float("inf")) + tl.zeros([16, KCP], dtype=tl.float32)
        bi = tl.zeros([16, KCP], dtype=tl.int32) + 1073741824
        for t in range(pid, V // 128, G):
            if PREFETCH > 0:
                tn = t + HEAD_PF * G
                if tn < V // 128:
                    _pf_span(HQ, tn * (128 * (H // 2)), 128 * (H // 2), 1, PREFETCH)
                    _pf_span(HST, tn * ((H // 128) * 128), 4096, 2, PREFETCH)   # 2 KB scales (+ next tile's; padded)
            rows = t * 128 + cols
            acc = tl.zeros([16, 128], dtype=tl.float32)
            for gi in range(0, H // 128):
                k0 = gi * 128
                hl = tl.load(XS_me + hrow[:, None] * H + (k0 + kk)[None, :], mask=hm[:, None], other=0.0)
                hh = tl.load(XS_me + hrow[:, None] * H + (k0 + 64 + kk)[None, :], mask=hm[:, None], other=0.0)
                hl = tl.minimum(tl.maximum(hl.to(tl.float32), -65504.0), 65504.0).to(tl.float16)
                hh = tl.minimum(tl.maximum(hh.to(tl.float32), -65504.0), 65504.0).to(tl.float16)
                p = tl.load(HQ + rows[None, :] * (H // 2) + (gi * 64 + kk)[:, None]).to(tl.int32)   # [64, 128]
                lo = ((p & 15) - 8).to(tl.float16)
                hi = ((p >> 4) - 8).to(tl.float16)
                part = tl.dot(hl, lo)
                part = tl.dot(hh, hi, acc=part)
                sc = tl.load(HST + t * ((H // 128) * 128) + gi * 128 + cols).to(tl.float32)
                acc += part * sc[None, :]
            bad = (rows == SUP0) | (rows == SUP1)
            acc = tl.where(bad[None, :], float("-inf"), acc)
            for tt in tl.static_range(2):
                v, i = tl.max(acc, axis=1, return_indices=True)
                cid = t * 128 + i
                acc = tl.where(cols[None, :] == i[:, None], float("-inf"), acc)
                mn = tl.min(bv, axis=1)
                pos = tl.min(tl.where(bv == mn[:, None], kcol[None, :], KCP), axis=1)
                sel = (kcol[None, :] == pos[:, None]) & (v > mn)[:, None]
                bv = tl.where(sel, v[:, None], bv)
                bi = tl.where(sel, cid[:, None], bi)
        for m in range(0, M):
            ids = tl.sum(tl.where(hrow[:, None] == m, bi, 0), axis=0)
            vq = tl.max(tl.where(hrow[:, None] == m, bv, float("-inf")), axis=0)
            ok = (kcol < KC) & (vq > float("-inf")) & (ids < V)
            ex = tl.zeros([KCP], dtype=tl.float32)
            for d0 in range(0, H, 128):
                ds = d0 + tl.arange(0, 128)
                hv = tl.load(XS_me + m * H + ds).to(tl.float32)
                wv = tl.load(HB + ids.to(tl.int64)[:, None] * H + ds[None, :], mask=ok[:, None], other=0.0)
                ex += tl.sum(wv.to(tl.float32) * hv[None, :], axis=1)
            scr = tl.where(ok, ex.to(tl.bfloat16).to(tl.float32), float("-inf"))
            best = tl.max(scr, axis=0)
            bid = tl.min(tl.where(ok & (scr == best), ids, 1073741824), axis=0)
            tl.store(HCV + m * G + pid, best)
            tl.store(HCI + m * G + pid, bid)

    @triton.jit
    def _final_tok(HCV, HCI, TOK, M, G, GP: tl.constexpr):
        gi = tl.arange(0, GP)
        gm = gi < G
        for m in range(0, M):
            v = tl.load(HCV + m * G + gi, mask=gm, other=float("-inf"), cache_modifier=".cg")
            i = tl.load(HCI + m * G + gi, mask=gm, other=1073741824, cache_modifier=".cg")
            best = tl.max(v, axis=0)
            tok = tl.min(tl.where(gm & (v == best), i, 1073741824), axis=0)
            fb = tl.min(i, axis=0)                     # all-NaN / no candidate: any candidate (draft token only)
            tok = tl.where(tok >= 1073741824, fb, tok)
            tok = tl.where(tok >= 1073741824, 0, tok)
            tl.store(TOK + m, tok.to(tl.int64))

    @triton.jit
    def _layer(l, b0, pid, G, M, eps, max_spin, NSEG, s_in,
               W8, WSC, NW, LSC, PART, XS_me, RES_me, QB, OB, AB, AML, AACC, ACNT, CNT, TIMES, t_arr, t_ex,
               SEQ, POS, COS, KC, VC, BT, sb, st, sh, sbt,
               w_off, s_off, n_off, n_prev, nxt_off, nxt_bytes,
               H: tl.constexpr, NQ: tl.constexpr, I: tl.constexpr, HD: tl.constexpr, KVH: tl.constexpr,
               QPK: tl.constexpr, QP: tl.constexpr, WIN: tl.constexpr, MP: tl.constexpr, MR: tl.constexpr,
               DOT: tl.constexpr, BK: tl.constexpr, BN_Q: tl.constexpr, BN_O: tl.constexpr, S_O: tl.constexpr,
               KB_O: tl.constexpr, BN_GU: tl.constexpr, BN_D: tl.constexpr, S_D: tl.constexpr, KB_D: tl.constexpr,
               TILE: tl.constexpr, BS: tl.constexpr, NSP: tl.constexpr, DC: tl.constexpr,
               PREFETCH: tl.constexpr, TIMING: tl.constexpr, WORK: tl.constexpr):
        """One decoder layer = 5 phases / 5 grid barriers (b0+1 .. b0+5)."""
        rows_p = tl.arange(0, MP)
        mrow = rows_p < M
        XR = XS_me + rows_p * H
        wq = w_off
        wo = wq + NQ * HD * H
        wgu = wo + H * NQ * HD
        wd = wgu + 2 * I * H
        sq = s_off
        so = sq + NQ * HD
        sgu = so + H
        sd = sgu + 2 * I
        # ---- Q: residual stream in, input_layernorm, q_proj
        if PREFETCH > 0:
            _pf_kv(KC, BT, sbt, sb, SEQ, M, pid, G, WIN, BS, PREFETCH)
        if WORK:
            x = _sum_part(PART, s_in, M, MR, H)
            if l > 0:
                t = _rms(x, NW + n_prev + 3 * H, eps, H)
                res = _ld_rows(RES_me, M, MR, H)
                h = _rnd(_rnd(t + res) * tl.load(LSC + l - 1))
            else:
                h = x
            tl.debug_barrier()
            _st_rows(RES_me, h, M, MR, H)
            _st_rows(XS_me, _rms(h, NW + n_off, eps, H), M, MR, H)
            tl.debug_barrier()
            _ph_direct(XR, mrow, W8 + wq, WSC + sq, QB, pid, G, H, NQ * HD, (NQ * HD) // BN_Q, MP, BN_Q, BK, DOT)
        _grid_sync(CNT, (b0 + 1) * G, max_spin, TIMES, t_arr + b0 + 1, t_ex + b0 + 1, TIMING)
        # ---- ATT
        if PREFETCH > 0:
            _pf_split(W8, wo, H * NQ * HD, pid, G, PREFETCH)
        if WORK:
            _ph_attn(QB, NW + n_off + 4 * H, COS, KC, VC, BT, sb, st, sh, sbt, SEQ, POS, AML, AACC, ACNT, OB, CNT,
                     M, NSEG, eps, max_spin, pid, G, NQ, HD, HD // 2, KVH, QPK, QP, WIN, TILE, BS, NSP, DC)
        _grid_sync(CNT, (b0 + 2) * G, max_spin, TIMES, t_arr + b0 + 2, t_ex + b0 + 2, TIMING)
        # ---- O: o_proj split-K
        if PREFETCH > 0:
            _pf_split(W8, wgu, 2 * I * H, pid, G, PREFETCH)
        if WORK:
            XO = OB + rows_p * (NQ * HD)
            _ph_partial(XO, XO, 0, 1.0, mrow, W8 + wo, WSC + so, NQ * HD, PART, M, H, pid, G, H // BN_O, S_O, KB_O,
                        (NQ * HD) // BK, MP, BN_O, BK, DOT, True, False)
        _grid_sync(CNT, (b0 + 3) * G, max_spin, TIMES, t_arr + b0 + 3, t_ex + b0 + 3, TIMING)
        # ---- GU: post-attn norm + residual, pre-FF norm, gate_up + GELU*up
        if PREFETCH > 0:
            _pf_split(W8, wd, H * I, pid, G, PREFETCH)
        if WORK:
            a = _sum_part(PART, S_O, M, MR, H)
            t2 = _rms(a, NW + n_off + H, eps, H)
            res2 = _ld_rows(RES_me, M, MR, H)
            h2 = _rnd(t2 + res2)
            tl.debug_barrier()
            _st_rows(RES_me, h2, M, MR, H)
            _st_rows(XS_me, _rms(h2, NW + n_off + 2 * H, eps, H), M, MR, H)
            tl.debug_barrier()
            _ph_gu(XR, mrow, W8 + wgu, WSC + sgu, AB, pid, G, I, H, I // BN_GU, MP, BN_GU, BK, DOT)
        _grid_sync(CNT, (b0 + 4) * G, max_spin, TIMES, t_arr + b0 + 4, t_ex + b0 + 4, TIMING)
        # ---- D: down split-K
        if PREFETCH > 0:
            _pf_split(W8, nxt_off, nxt_bytes, pid, G, PREFETCH)
        if WORK:
            XA = AB + rows_p * I
            _ph_partial(XA, XA, 0, 1.0, mrow, W8 + wd, WSC + sd, I, PART, M, H, pid, G, H // BN_D, S_D, KB_D,
                        I // BK, MP, BN_D, BK, DOT, True, False)
        _grid_sync(CNT, (b0 + 5) * G, max_spin, TIMES, t_arr + b0 + 5, t_ex + b0 + 5, TIMING)

    @triton.jit
    def _draft_mk_kernel(
            TOK, HIN, POS, SEQ, EMB, W8, WSC, NW, LSC, HQ, HST, HB,
            KS, VS, BTS, KF, VF, BTF, COSS, COSF, DH,
            PART, XS, RESC, QB, OB, AB, AML, AACC, ACNT, HCV, HCI, CNT, TIMES,
            M, normalizer, eps, max_spin, NSEG_S, NSEG_F,
            sb_s, st_s, sh_s, sbt_s, sb_f, st_f, sh_f, sbt_f,
            H: tl.constexpr, E: tl.constexpr, NQ: tl.constexpr, I: tl.constexpr, V: tl.constexpr,
            WIN: tl.constexpr, HD_S: tl.constexpr, HD_F: tl.constexpr, KVH_S: tl.constexpr, KVH_F: tl.constexpr,
            OFF_L0: tl.constexpr, LSZ_S: tl.constexpr, OFF_L3: tl.constexpr, OFF_POST: tl.constexpr,
            SOFF_L0: tl.constexpr, SLSZ_S: tl.constexpr, SOFF_L3: tl.constexpr, SOFF_POST: tl.constexpr,
            NLSZ_S: tl.constexpr, NOFF_L3: tl.constexpr, NOFF_FIN: tl.constexpr,
            MP: tl.constexpr, MR: tl.constexpr, DOT: tl.constexpr, BK: tl.constexpr,
            BN_PRE: tl.constexpr, S_PRE: tl.constexpr, KB_PRE: tl.constexpr, BN_QS: tl.constexpr,
            BN_QF: tl.constexpr, BN_OS: tl.constexpr, S_OS: tl.constexpr, KB_OS: tl.constexpr,
            BN_OF: tl.constexpr, S_OF: tl.constexpr, KB_OF: tl.constexpr, BN_GU: tl.constexpr,
            BN_D: tl.constexpr, S_D: tl.constexpr, KB_D: tl.constexpr, BN_POST: tl.constexpr,
            QP: tl.constexpr, QPK_S: tl.constexpr, QPK_F: tl.constexpr, TILE_S: tl.constexpr,
            TILE_F: tl.constexpr, BS_S: tl.constexpr, BS_F: tl.constexpr, NSP_S: tl.constexpr,
            NSP_F: tl.constexpr, DC: tl.constexpr, KC: tl.constexpr, KCP: tl.constexpr, GP: tl.constexpr,
            SUP0: tl.constexpr, SUP1: tl.constexpr, PREFETCH: tl.constexpr, HEAD_PF: tl.constexpr,
            PF_NEXT: tl.constexpr, PF_NEXT_BYTES: tl.constexpr, TIMING: tl.constexpr, WORK: tl.constexpr,
            NPH: tl.constexpr):
        pid = tl.program_id(0)
        G = tl.num_programs(0)
        t_ex = pid * NPH
        t_arr = (G + pid) * NPH
        _stamp(TIMES, t_ex, TIMING)
        rows_p = tl.arange(0, MP)
        mrow = rows_p < M
        XS_me = XS + pid * (16 * H)
        RES_me = RESC + pid * (16 * H)
        # ---- phase 0: pre_projection; x = [embed(tok) * normalizer | h_in] assembled in the K loop
        if PREFETCH > 0:
            _pf_split(W8, OFF_L0, NQ * HD_S * H, pid, G, PREFETCH)       # layer-0 q_proj (next phase)
        if WORK:
            tok = tl.load(TOK + rows_p, mask=mrow, other=0)
            XR1 = EMB + tok.to(tl.int64) * E
            XR2 = HIN + rows_p.to(tl.int64) * E
            _ph_partial(XR1, XR2, E, normalizer, mrow, W8, WSC, 2 * E, PART, M, H, pid, G, H // BN_PRE, S_PRE,
                        KB_PRE, (2 * E) // BK, MP, BN_PRE, BK, DOT, False, True)
        _grid_sync(CNT, G, max_spin, TIMES, t_arr + 1, t_ex + 1, TIMING)
        # ---- sliding layers (one compiled body, dynamic layer index)
        for l in range(0, 3):
            nxt_off = tl.where(l < 2, OFF_L0 + (l + 1) * LSZ_S, OFF_L3)
            nxt_bytes = tl.where(l < 2, NQ * HD_S * H, NQ * HD_F * H)
            s_in = tl.where(l == 0, S_PRE, S_D)
            _layer(l, 1 + 5 * l, pid, G, M, eps, max_spin, NSEG_S, s_in,
                   W8, WSC, NW, LSC, PART, XS_me, RES_me, QB, OB, AB, AML, AACC, ACNT + l * (M * 8), CNT, TIMES,
                   t_arr, t_ex, SEQ, POS, COSS, KS, VS, BTS, sb_s, st_s, sh_s, sbt_s,
                   OFF_L0 + l * LSZ_S, SOFF_L0 + l * SLSZ_S, l * NLSZ_S, (l - 1) * NLSZ_S, nxt_off, nxt_bytes,
                   H, NQ, I, HD_S, KVH_S, QPK_S, QP, WIN, MP, MR, DOT, BK, BN_QS, BN_OS, S_OS, KB_OS, BN_GU,
                   BN_D, S_D, KB_D, TILE_S, BS_S, NSP_S, DC, PREFETCH, TIMING, WORK)
        # ---- full-attention layer 3
        _layer(3, 16, pid, G, M, eps, max_spin, NSEG_F, S_D,
               W8, WSC, NW, LSC, PART, XS_me, RES_me, QB, OB, AB, AML, AACC, ACNT + 3 * (M * 8), CNT, TIMES,
               t_arr, t_ex, SEQ, POS, COSF, KF, VF, BTF, sb_f, st_f, sh_f, sbt_f,
               OFF_L3, SOFF_L3, NOFF_L3, 2 * NLSZ_S, OFF_POST, E * H,
               H, NQ, I, HD_F, KVH_F, QPK_F, QP, 0, MP, MR, DOT, BK, BN_QF, BN_OF, S_OF, KB_OF, BN_GU,
               BN_D, S_D, KB_D, TILE_F, BS_F, NSP_F, DC, PREFETCH, TIMING, WORK)
        # ---- final: residual out, final norm -> dh, post_projection -> bb (in place over h_in), head -> token
        if PREFETCH > 0:
            if pid < V // 128:
                _pf_span(HQ, pid * (128 * (H // 2)), 128 * (H // 2), 1, PREFETCH)   # first head tile
        if WORK:
            x = _sum_part(PART, S_D, M, MR, H)
            t = _rms(x, NW + NOFF_L3 + 3 * H, eps, H)
            res = _ld_rows(RES_me, M, MR, H)
            h = _rnd(_rnd(t + res) * tl.load(LSC + 3))
            dh = _rms(h, NW + NOFF_FIN, eps, H)
            tl.debug_barrier()
            _st_rows(XS_me, dh, M, MR, H)
            if pid == 0:
                _st_rows(DH, dh, M, MR, H)
            tl.debug_barrier()
            XR = XS_me + rows_p * H
            _ph_direct(XR, mrow, W8 + OFF_POST, WSC + SOFF_POST, HIN, pid, G, H, E, E // BN_POST, MP, BN_POST, BK,
                       DOT)
            _ph_head(XS_me, HQ, HST, HB, HCV, HCI, M, pid, G, H, V, KC, KCP, SUP0, SUP1, HEAD_PF, PREFETCH)
        if PREFETCH > 0:
            if PF_NEXT:
                _pf_split(W8, 0, PF_NEXT_BYTES, pid, G, PREFETCH)      # next pass: pre_projection + layer-0 q
        tl.debug_barrier()
        _stamp(TIMES, t_ex + NPH - 1, TIMING)
        prev = tl.atomic_add(CNT + 1, 1, sem="acq_rel", scope="gpu")
        if prev == G - 1:      # last CTA of the pass: final token, then reset every counter for the next launch
            if WORK:
                _final_tok(HCV, HCI, TOK, M, G, GP)
            z = tl.zeros([128], dtype=tl.int32)
            for i0 in range(0, 4 * M * 8, 128):
                idx = i0 + tl.arange(0, 128)
                tl.store(ACNT + idx, z, mask=idx < 4 * M * 8)
            tl.atomic_xchg(CNT, 0)
            tl.atomic_xchg(CNT + 1, 0)
else:
    _draft_mk_kernel = None


# ---------------------------------------------------------------------------------------------------- launcher
class DraftMegakernel:
    """Owns the packed FP8 draft, the INT4 head copy (tile-major scales), workspace and counters for one M.

    wq: draft_megakernel_ref.quantize_weights(...) output (needs "head" BF16 [V, H] and "head_q" INT4 dict);
    emb: the TARGET embedding [V, E] BF16. ``prepare(M, kv, rope)`` once (before CUDA-graph capture), then
    ``launch(tok, h_in, pos, seq, dh)`` per pass: tok [M] int64 is replaced by the drafted token and h_in [M, E] BF16
    by the backbone hidden (the next pass's inputs), dh [M, H] BF16 receives the draft hidden state."""

    def __init__(self, wq: dict, emb, cfg: MKConfig | None = None, d: Dims = DIMS, normalizer: float = 62.0,
                 packed: dict | None = None):
        if torch is None:
            raise RuntimeError("torch unavailable")
        self.cfg = cfg or MKConfig()
        self.d = d
        self.normalizer = float(normalizer)
        self.packed = packed if packed is not None else pack_weights(wq, d)
        dev = self.packed["W8"].device
        self.device = dev
        self.emb = emb
        self.hq = wq["head_q"]["q"].contiguous()
        if "HST" not in self.packed:
            self.packed["HST"] = head_scales_tiled(wq["head_q"]["s"])
        self.hst = self.packed["HST"]
        self.hb = wq["head"].contiguous()
        sms = torch.cuda.get_device_properties(dev).multi_processor_count if dev.type == "cuda" else 188
        self.G = self.cfg.ctas or sms
        if self.G > sms:
            raise ValueError(f"grid {self.G} > {sms} SMs: CTAs would not all be co-resident (deadlock)")
        self.plan = None
        self.compiled = None

    def prepare(self, M: int, kv: dict, rope: dict) -> dict:
        d = self.d
        self.plan = plan_launch(M, self.G, self.cfg, d)
        sz = self.plan["sizes"]
        f32, bf = torch.float32, torch.bfloat16
        dev = self.device
        self.ws = {"PART": torch.empty(sz["part"], dtype=f32, device=dev),
                   "XS": torch.zeros(sz["xs"], dtype=bf, device=dev),
                   "RESC": torch.zeros(sz["resc"], dtype=bf, device=dev),
                   "QB": torch.empty(sz["qb"], dtype=bf, device=dev), "OB": torch.empty(sz["ob"], dtype=bf, device=dev),
                   "AB": torch.empty(sz["ab"], dtype=bf, device=dev),
                   "AML": torch.empty(sz["aml"], dtype=f32, device=dev),
                   "AACC": torch.empty(sz["aacc"], dtype=f32, device=dev),
                   "ACNT": torch.zeros(sz["acnt"], dtype=torch.int32, device=dev),
                   "HCV": torch.empty(sz["hcv"], dtype=f32, device=dev),
                   "HCI": torch.empty(sz["hcv"], dtype=torch.int32, device=dev),
                   "CNT": torch.zeros(sz["cnt"], dtype=torch.int32, device=dev),
                   "TIMES": torch.zeros(sz["times"], dtype=torch.int64, device=dev)}
        self.kv = {}
        for typ in ("sliding", "full"):
            k, v, bt = kv[typ]
            if k.stride() != v.stride() or k.stride(-1) != 1 or bt.dtype != torch.int32 or not bt.is_contiguous():
                raise ValueError(f"{typ}: K/V views must share strides (last dim contiguous), block table int32")
            sb, st, sh, _ = k.stride()
            if (sb * 2) % 4096:
                raise ValueError(f"{typ}: page bytes {sb * 2} not a multiple of 4096 (KV prefetch granule)")
            self.kv[typ] = (k, v, bt, sb, st, sh, bt.stride(0), k.shape[1])
        self.rope = (rope["sliding"].contiguous(), rope["full"].contiguous())
        return self.plan

    def launch(self, tok, h_in, pos, seq, dh):
        if _draft_mk_kernel is None:
            raise RuntimeError(f"triton unavailable ({TRITON_ERR})")
        p, ws, P = self.plan, self.ws, self.packed
        M = p["M"]
        if tok.shape[0] != M or tok.dtype != torch.int64 or h_in.dtype != torch.bfloat16 or not h_in.is_contiguous():
            raise ValueError("tok int64 [M], h_in BF16 [M, E] contiguous")
        if pos.dtype != torch.int32 or seq.dtype != torch.int32:
            raise ValueError("pos / seq must be int32 [M]")
        ks, vs, bts, sb_s, st_s, sh_s, sbt_s, bs_s = self.kv["sliding"]
        kf, vf, btf, sb_f, st_f, sh_f, sbt_f, bs_f = self.kv["full"]
        ce = dict(p["constexpr"], BS_S=bs_s, BS_F=bs_f)
        self.compiled = _draft_mk_kernel[(self.G,)](
            tok, h_in, pos, seq, self.emb, P["W8"], P["WSC"], P["NW"], P["LSC"], self.hq, self.hst, self.hb,
            ks, vs, bts, kf, vf, btf, self.rope[0], self.rope[1], dh,
            ws["PART"], ws["XS"], ws["RESC"], ws["QB"], ws["OB"], ws["AB"], ws["AML"], ws["AACC"], ws["ACNT"],
            ws["HCV"], ws["HCI"], ws["CNT"], ws["TIMES"],
            M, self.normalizer, self.d.eps, self.cfg.max_spin, p["nseg_s"], p["nseg_f"],
            sb_s, st_s, sh_s, sbt_s, sb_f, st_f, sh_f, sbt_f,
            num_warps=self.cfg.warps, num_stages=self.cfg.stages, **ce)
        return self.compiled

    # ------------------------------------------------------------------------------------------- diagnostics
    def info(self) -> dict:
        c = self.compiled
        out = {"G": self.G, "plan_gemv": self.plan["gemv"] if self.plan else None,
               "nseg": (self.plan["nseg_s"], self.plan["nseg_f"]) if self.plan else None}
        if c is not None:
            for k in ("n_regs", "n_spills"):
                out[k] = getattr(c, k, None)
            md = getattr(c, "metadata", None)
            out["shared"] = getattr(md, "shared", None) if md is not None else None
        return out

    def flags(self) -> dict:
        """Host sync: spin-timeout flag (1 grid barrier, 2 combine wait) and counters left non-zero (must be 0)."""
        cnt = self.ws["CNT"].tolist()
        return {"timeout_flag": cnt[2], "barrier_counter": cnt[0], "done_counter": cnt[1],
                "attn_counters_nonzero": int((self.ws["ACNT"] != 0).sum())}

    def reset(self):
        self.ws["CNT"].zero_()
        self.ws["ACNT"].zero_()

    def phase_times_us(self) -> dict:
        """From a timing=1 launch: per-phase duration (CTA-0 exits and max over CTAs) and barrier skew."""
        G = self.G
        t = self.ws["TIMES"].view(2, G, NPH).double().cpu()
        ex, arr = t[0], t[1]
        out = {}
        bnds = list(range(0, N_BARRIERS + 1)) + [NPH - 1]
        for i, name in enumerate(PHASES):
            a, b = bnds[i], bnds[i + 1]
            dur = (ex[:, b] - ex[:, a]) / 1e3
            rec = {"cta0_us": round(float(dur[0]), 2), "max_us": round(float(dur.max()), 2)}
            if 1 <= b <= N_BARRIERS:
                skew = (arr[:, b].max() - arr[:, b].min()) / 1e3
                wait = (ex[:, b] - arr[:, b]).mean() / 1e3
                rec.update({"arrive_skew_us": round(float(skew), 2), "mean_wait_us": round(float(wait), 2)})
            out[name] = rec
        out["total_us"] = round(float((ex[:, NPH - 1].max() - ex[:, 0].min()) / 1e3), 2)
        return out


def _cpu_selfcheck() -> dict:  # pragma: no cover - manual smoke
    return {"layout_total": weight_layout()["w_total"], "plan_M1": plan_launch(1, 188)["gemv"]["pre"],
            "floor_M1_1k": round(byte_floor(1, 1024)["floor_us"], 1), "pi": math.pi}
