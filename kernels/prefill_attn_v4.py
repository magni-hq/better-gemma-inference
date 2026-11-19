"""Kernel lab v4: chunk-streamed Gluon prefill attention for Gemma 4 12B on sm_120 (RTX PRO 6000 Blackwell).

Same problem, packed-row layout and math as kernels/prefill_attn_v2.py (read its docstring first): one program owns
BLOCK_M (query token, head-in-group) rows sharing one KV head (row r = token r // G, head r % G), online softmax in
exp2 with fp32 accumulators, P cast to the KV dtype for the PV MMA -> lossless up to FP reduction order. Target: the
global layers (head_dim 512, 16 q : 1 KV head, full causal), v2's `gl_m32_n32_w2x2` at ~190 TFLOPS.

Why v2 stops near 190 TFLOPS (estimate, per KV tile and CTA; ~890 dense-MMA FLOP/clk/SM vs 128 B/clk/SM shared):
  * Shared-memory bandwidth. gl_m32_n32_w2x2 (4 warps, warp grid [2, 2]) re-reads its Q rows (16 x 512) and half a K
    tile per warp for QK, a [32, 256] V slice per warp for PV, and cp.async writes 64 KB of K/V: ~256 KB of shared
    traffic per 2.1 MFLOP = 8.2 FLOP/B, i.e. ~1050 FLOP/clk if shared memory ran at 100 % - at the MMA peak already,
    so ldmatrix bank conflicts / issue overhead make it co-limiting.
  * L2 intensity = BLOCK_M FLOP per K/V byte: 32 for BLOCK_M 32 (~280 TFLOPS ceiling at ~8.7 TB/s).
  * 4 warps per SM, single-buffered whole-tile K/V copies (wait, compute, wait): little latency hiding.
BLOCK_M 64 halves L2 traffic and raises the per-warp S width, but whole K and V tiles of 64 x 512 do not fit next to
a 64 KB Q tile in 99 KB (v2's BLOCK_M 64 variants had to use 16-token tiles, which are worse for shared memory).

v4 design ("cs" = chunk-streamed):
  * K and V tiles are streamed through ONE shared-memory ring of [BLOCK_N, CD] column chunks (CD = 64 or 128):
    per KV tile the chunk sequence is K[:, 0:CD], ..., K[:, D-CD:D], V[:, 0:CD], ..., V[:, D-CD:D] (2 * NC chunks,
    NC = D / CD). The ring has STAGES slots and the copy of chunk g + STAGES - 1 is issued while chunk g is consumed,
    continuously across the K -> V boundary and across KV tiles (FA2-style d-chunked QK, Ampere multistage
    pipeline). One cp.async.wait_group + one barrier per chunk; tiles past the causal end are zero-filled copies
    (uniform group count). Shared memory: Q (BLOCK_M x D) + STAGES x BLOCK_N x CD (+ the P tile), so BLOCK_M 64 with
    BLOCK_N 64 fits (64 + 16..24 + 8 KB).
  * PV in column chunks: O is NC separate [BLOCK_M, CD] fp32 accumulators (acc0..acc7, static), V chunk c feeds
    accumulator c. No QK recomputation (unlike v1's dv split).
  * Warp grid [WM, WN] as v2; with WN > 1 the bf16 P tile goes through an explicit [BLOCK_M, BLOCK_N] shared buffer
    (one store, one barrier, one dot-operand load per tile) instead of the compiler's convert_layout scratch.
  * Causal/window masks only on tiles that need them (diagonal, window edge, tail), as v3.
  * KV row addresses (paged gather through the block table, int64) computed once per tile and reused by all 2 * NC
    chunk copies (v2/v3 recompute them per copy). PAGED = False reads a contiguous [S, KVH, D] tensor instead (the
    request's first KV row comes from BT[req, 0]), so the lab and serving share ONE kernel.
  * Work order: the host work table (request, row block), latest (longest causal prefix) row block first.
Estimated gain for cs_m64_n64_c64_w4x2: ~10.6 FLOP per shared byte (vs 8.2), 64 FLOP per L2 byte (vs 32), 8 warps per
SM with a 2-3 deep copy pipeline. Unmeasured: see kernels/prefill_attn_v4_bench.py.

Not done (and why): sharing one KV tile for QK and PV - Gemma 4's `attention_k_eq_v` shares the projection WEIGHTS,
but vLLM 0.33 caches K = RoPE(k_norm(x Wk)) and V = v_norm(x Wk) (scale-free RMSNorm, no RoPE): different values, so
both tiles must be read. wgmma / tcgen05 / TMEM (not on sm_120). Persistent kernels (the block scheduler already runs
the heaviest-first work table greedily; split-KV in v2 did not win).

The kernel text between the "v4 kernel" markers is copied verbatim into src/g4bench/patches/prefill_attn_g4.py (the
serving runtime cannot import kernels/); tests/test_patch_prefill_attn_g4.py checks the two copies are identical.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

LOG2E = 1.4426950408889634
SMEM_LIMIT = 101376  # sm_120 max dynamic shared memory per block (99 KB)
SMEM_MARGIN = 1024   # compiler scratch (cross-warp row max / sum when WN > 1)

try:  # Gluon (Triton >= 3.5); every v4 variant needs it
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
    from triton.experimental.gluon.language.nvidia.ampere import mma_v2
    GLUON_ERROR = None
except Exception as e:  # noqa: BLE001
    gluon = gl = cp = mma_v2 = None
    GLUON_ERROR = repr(e)[:300]


class V4Variant(NamedTuple):
    name: str
    block_m: int     # (token, head) rows per program == 16 * wm
    block_n: int     # KV tokens per tile
    chunk: int       # CD: head-dim columns per ring chunk (QK k-slice, PV output slice)
    wm: int          # warp grid rows (16 query rows each)
    wn: int          # warp grid columns (split of S columns and of each O chunk)
    stages: int      # ring slots (copy lookahead = stages - 1 chunks)
    kw_qk: int = 8   # DotOperand k_width for Q/K
    kw_pv: int = 2   # DotOperand k_width for P/V

    @property
    def warps(self) -> int:
        return self.wm * self.wn


def _cs(name, bm, bn, cd, wm, wn, stages):
    return V4Variant(name, bm, bn, cd, wm, wn, stages)


# Global layer: head_dim 512, G = 16 (BLOCK_M 32 / 64 = 2 / 4 tokens). smem = Q + ring + P (wn > 1).
GLOBAL_VARIANTS = {v.name: v for v in [
    _cs("cs_m64_n64_c64_w4x2_s2", 64, 64, 64, 4, 2, 2),     # 64K + 2 x 8K + 8K = 88K, 8 warps, acc 128 regs
    _cs("cs_m64_n64_c64_w4x2_s3", 64, 64, 64, 4, 2, 3),     # 96K (dynamic ring slots)
    _cs("cs_m64_n32_c64_w4x2_s4", 64, 32, 64, 4, 2, 4),     # 64K + 4 x 4K + 4K = 84K
    _cs("cs_m64_n32_c64_w4x2_s6", 64, 32, 64, 4, 2, 6),     # 92K
    _cs("cs_m64_n32_c128_w4x2_s3", 64, 32, 128, 4, 2, 3),   # 64K + 3 x 8K + 4K = 92K, 4 PV chunks
    _cs("cs_m64_n64_c64_w4x4_s2", 64, 64, 64, 4, 4, 2),     # 16 warps, acc 64 regs
    _cs("cs_m32_n64_c64_w2x2_s4", 32, 64, 64, 2, 2, 4),     # 32K + 32K + 4K = 68K, 4 warps
    _cs("cs_m32_n32_c64_w2x2_s2", 32, 32, 64, 2, 2, 2),     # 32K + 8K + 2K = 42K -> 2 CTAs / SM
    _cs("cs_m32_n32_c64_w2x2_s4", 32, 32, 64, 2, 2, 4),     # 50K
]}
# Sliding layer: head_dim 256, G = 2, window 1024 (WN = 1: P stays in registers).
SLIDING_VARIANTS = {v.name: v for v in [
    _cs("cs_m64_n64_c64_w4x1_s4", 64, 64, 64, 4, 1, 4),     # 32K + 32K = 64K
    _cs("cs_m64_n64_c64_w4x1_s2", 64, 64, 64, 4, 1, 2),     # 48K -> 2 CTAs / SM
    _cs("cs_m64_n32_c64_w4x1_s4", 64, 32, 64, 4, 1, 4),     # 48K -> 2 CTAs / SM
    _cs("cs_m128_n32_c64_w8x1_s4", 128, 32, 64, 8, 1, 4),   # 64K + 16K = 80K, 8 warps
    _cs("cs_m128_n64_c64_w8x1_s2", 128, 64, 64, 8, 1, 2),   # 80K
]}


def variants_for(head_dim: int) -> dict:
    return GLOBAL_VARIANTS if head_dim == 512 else SLIDING_VARIANTS


def smem_bytes(v, head_dim: int, elt: int = 2) -> int:
    """Explicit shared-memory buffers: Q tile + ring + the P exchange tile (wn > 1)."""
    p_x = v.block_m * v.block_n * elt if v.wn > 1 else 0
    return v.block_m * head_dim * elt + v.stages * v.block_n * v.chunk * elt + p_x


def fit_error(v, head_dim: int, group: int) -> str | None:
    """None if variant ``v`` can run this layer shape, else why not (pure Python; mirrors the kernel's assumptions)."""
    if head_dim <= 0 or head_dim & (head_dim - 1):
        return f"head_dim {head_dim} not a power of two"
    if v.chunk <= 0 or head_dim % v.chunk:
        return f"chunk {v.chunk} does not divide head_dim {head_dim}"
    nc = head_dim // v.chunk
    if nc not in (2, 4, 8):
        return f"{nc} head-dim chunks (supported: 2, 4, 8 accumulators)"
    if v.block_m != 16 * v.wm:
        return "block_m must be 16 * wm"
    if group <= 0 or v.block_m % group:
        return f"block_m {v.block_m} not a multiple of the group size {group}"
    if v.block_n % 16 or v.block_n % (8 * v.wn) or v.chunk % (8 * v.wn) or v.chunk % 32:
        return "block_n / chunk not multiples of the MMA tile for this warp grid"
    if v.chunk // 8 > 32:
        return "chunk > 256"
    rows = (32 // (v.chunk // 8)) * v.wm * v.wn
    if rows > v.block_n or rows > v.block_m:
        return f"cp.async layout covers {rows} rows > the tile (block_n {v.block_n}, block_m {v.block_m})"
    if not 2 <= v.stages <= 2 * nc:
        return f"stages {v.stages} outside [2, {2 * nc}]"
    need = smem_bytes(v, head_dim) + SMEM_MARGIN
    if need > SMEM_LIMIT:
        return f"needs >= {need} B shared memory > {SMEM_LIMIT}"
    return None


def launch_meta(v, head_dim: int) -> dict:
    """Constexpr launch parameters of ``_g4_pfa_v4_fwd`` (shared by the lab and the serving runtime)."""
    nc = head_dim // v.chunk
    tpc = min(32, v.chunk // 8)
    p_row = v.block_n * 2
    p_pp = 1 if p_row >= 128 else 128 // p_row
    return dict(BLOCK_M=v.block_m, BLOCK_N=v.block_n, CD=v.chunk, NC=nc, STAGES=v.stages,
                STATIC_SLOTS=(2 * nc) % v.stages == 0, WM=v.wm, WN=v.wn, NW=v.wm * v.wn, TPR=32 // tpc, TPC=tpc,
                KW_QK=v.kw_qk, KW_PV=v.kw_pv, P_PP=p_pp, P_MP=8 // p_pp, num_warps=v.wm * v.wn)


# --- v4 kernel begin (identical in kernels/prefill_attn_v4.py and src/g4bench/patches/prefill_attn_g4.py) ---
if gluon is not None:
    @gluon.jit
    def _g4_v4_rows(bt_row, n0, n_hi, stride_kb, stride_ks,
                    ROWS: gl.constexpr, BLOCK_SIZE: gl.constexpr, PAGED: gl.constexpr, lay: gl.constexpr):
        """int64 element offsets (relative to the KV head base) of KV rows [n0, n0 + ROWS) of one request, and their
        validity (row < n_hi). PAGED: row j at page BT[req, j // BLOCK_SIZE], slot j % BLOCK_SIZE (table entries of
        invalid rows never read); else contiguous rows starting at BT[req, 0]."""
        offs_n = n0 + gl.arange(0, ROWS, layout=lay)
        ok = offs_n < n_hi
        if PAGED:
            page = gl.load(bt_row + offs_n // BLOCK_SIZE, mask=ok, other=0).to(gl.int64)
            row = page * stride_kb + (offs_n % BLOCK_SIZE).to(gl.int64) * stride_ks
        else:
            row = (gl.load(bt_row) + offs_n).to(gl.int64) * stride_ks
        return row, ok

    @gluon.jit
    def _g4_v4_issue(dst, k_base, v_base, rows, ok, C2: gl.constexpr, NC: gl.constexpr, CD: gl.constexpr,
                     blk: gl.constexpr):
        """cp.async chunk C2 of a KV tile into ring slot ``dst`` as one commit group: C2 < NC -> K[:, C2*CD +: CD],
        else V[:, (C2-NC)*CD +: CD]; invalid rows zero-filled."""
        offs_d = gl.arange(0, CD, layout=gl.SliceLayout(0, blk))
        msk = gl.expand_dims(ok, 1) & gl.expand_dims(offs_d < CD, 0)
        if C2 < NC:
            ptrs = k_base + gl.expand_dims(rows, 1) + gl.expand_dims(C2 * CD + offs_d, 0)
        else:
            ptrs = v_base + gl.expand_dims(rows, 1) + gl.expand_dims((C2 - NC) * CD + offs_d, 0)
        cp.async_load(dst, ptrs, mask=msk)
        cp.commit_group()

    @gluon.jit
    def _g4_v4_step_issue(ring, g0, k_base, v_base, r_cur, ok_cur, r_nxt, ok_nxt, C2: gl.constexpr,
                          NC: gl.constexpr, CD: gl.constexpr, STAGES: gl.constexpr, STATIC_SLOTS: gl.constexpr,
                          blk: gl.constexpr):
        """Issue stream chunk g0 + C2 (C2 >= 2 * NC: chunk C2 - 2 * NC of the next KV tile) into its ring slot."""
        if STATIC_SLOTS:
            dst = ring.index(C2 % STAGES)
        else:
            dst = ring.index((g0 + C2) % STAGES)
        if C2 < 2 * NC:
            _g4_v4_issue(dst, k_base, v_base, r_cur, ok_cur, C2, NC, CD, blk)
        else:
            _g4_v4_issue(dst, k_base, v_base, r_nxt, ok_nxt, C2 - 2 * NC, NC, CD, blk)

    @gluon.jit
    def _g4_pfa_v4_fwd(
        Q, KC, VC, Out, BT, CU, SEQ, WORK, qk_scale,
        stride_qt, stride_qh, stride_kb, stride_ks, stride_kh, stride_ot, stride_oh, stride_bt,
        G: gl.constexpr, HEAD_DIM: gl.constexpr, WINDOW: gl.constexpr, BLOCK_SIZE: gl.constexpr,
        PAGED: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, CD: gl.constexpr, NC: gl.constexpr,
        STAGES: gl.constexpr, STATIC_SLOTS: gl.constexpr, WM: gl.constexpr, WN: gl.constexpr, NW: gl.constexpr,
        TPR: gl.constexpr, TPC: gl.constexpr, KW_QK: gl.constexpr, KW_PV: gl.constexpr,
        P_PP: gl.constexpr, P_MP: gl.constexpr,
    ):
        """v4 chunk-streamed prefill attention over a varlen batch (see kernels/prefill_attn_v4.py). Program =
        (work item, KV head); work item = (request, row block) from WORK. K and V share strides (one row-offset
        vector per tile). Commit-group order: Q, then the chunk stream; before consuming stream chunk g every
        thread waits until at most STAGES - 2 newer groups are pending, then one barrier; the copy of chunk
        g + STAGES - 1 then reuses the slot chunk g - 1 occupied."""
        L: gl.constexpr = STAGES - 1
        mma: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[WM, WN], instr_shape=[16, 8])
        dot_a_qk: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=KW_QK)
        dot_b_qk: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=KW_QK)
        dot_a_pv: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=KW_PV)
        dot_b_pv: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=KW_PV)
        blk: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 8], threads_per_warp=[TPR, TPC],
                                             warps_per_cta=[NW, 1], order=[1, 0])
        smem_l: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=8, order=[1, 0])
        row_l: gl.constexpr = gl.SliceLayout(1, mma)
        col_l: gl.constexpr = gl.SliceLayout(0, mma)
        nrow_l: gl.constexpr = gl.SliceLayout(1, blk)

        w = gl.program_id(0)
        kvh = gl.program_id(1)
        req = gl.load(WORK + 2 * w)
        mb = gl.load(WORK + 2 * w + 1)
        q0 = gl.load(CU + req)
        T = gl.load(CU + req + 1) - q0
        start = gl.load(SEQ + req) - T          # context length (tokens before this chunk)

        t_lo = (mb * BLOCK_M) // G
        t_hi = gl.minimum((mb * BLOCK_M + BLOCK_M - 1) // G, T - 1)
        q_first = start + t_lo                  # smallest / largest query position of the block
        q_last = start + t_hi                   # (padded rows duplicate the last token, never stored)
        j_hi = q_last + 1
        if WINDOW > 0:
            j_lo = (gl.maximum(q_first - WINDOW + 1, 0) // BLOCK_N) * BLOCK_N
        else:
            j_lo = start * 0

        q_smem = gl.allocate_shared_memory(Q.dtype.element_ty, [BLOCK_M, HEAD_DIM], smem_l)
        ring = gl.allocate_shared_memory(KC.dtype.element_ty, [STAGES, BLOCK_N, CD], smem_l)

        # Q tile -> smem once (rows past T * G zero-filled, never stored)
        offs_qr = mb * BLOCK_M + gl.arange(0, BLOCK_M, layout=nrow_l)
        q_row = (q0 + offs_qr // G) * stride_qt + (kvh * G + offs_qr % G) * stride_qh
        offs_qd = gl.arange(0, CD, layout=gl.SliceLayout(0, blk))
        q_msk = gl.expand_dims(offs_qr < T * G, 1) & gl.expand_dims(offs_qd < CD, 0)
        for i in gl.static_range(NC):
            cp.async_load(q_smem.slice(i * CD, CD, dim=1),
                          Q + gl.expand_dims(q_row, 1) + gl.expand_dims(i * CD + offs_qd, 0), mask=q_msk)
        cp.commit_group()

        bt_row = BT + req.to(gl.int64) * stride_bt
        k_base = KC + kvh * stride_kh
        v_base = VC + kvh * stride_kh
        r_cur, ok_cur = _g4_v4_rows(bt_row, j_lo, j_hi, stride_kb, stride_ks, BLOCK_N, BLOCK_SIZE, PAGED, nrow_l)
        for c in gl.static_range(L):            # prologue: stream chunks 0 .. L-1 (all in the first tile)
            _g4_v4_issue(ring.index(c), k_base, v_base, r_cur, ok_cur, c, NC, CD, blk)

        offs_m = mb * BLOCK_M + gl.arange(0, BLOCK_M, layout=row_l)
        qpos = start + gl.minimum(offs_m // G, T - 1)
        m_i = gl.full([BLOCK_M], float("-inf"), gl.float32, row_l)
        l_i = gl.zeros([BLOCK_M], gl.float32, row_l)
        acc0 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc1 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc2 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc3 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc4 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc5 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc6 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc7 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        if WN > 1:
            p_l: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=P_PP, max_phase=P_MP, order=[1, 0])
            p_smem = gl.allocate_shared_memory(VC.dtype.element_ty, [BLOCK_M, BLOCK_N], p_l)

        for n0 in range(j_lo, j_hi, BLOCK_N):
            g0 = ((n0 - j_lo) // BLOCK_N) * (2 * NC)    # stream index of this tile's first chunk
            r_nxt, ok_nxt = _g4_v4_rows(bt_row, n0 + BLOCK_N, j_hi, stride_kb, stride_ks, BLOCK_N, BLOCK_SIZE,
                                        PAGED, nrow_l)
            # ---- S = Q K^T over NC K chunks
            s = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mma)
            for c in gl.static_range(NC):
                cp.wait_group(L - 1)
                gl.barrier()
                _g4_v4_step_issue(ring, g0, k_base, v_base, r_cur, ok_cur, r_nxt, ok_nxt, c + L, NC, CD, STAGES,
                                  STATIC_SLOTS, blk)
                qa = q_smem.slice(c * CD, CD, dim=1).load(dot_a_qk)
                if STATIC_SLOTS:
                    k_sl = ring.index(c % STAGES)
                else:
                    k_sl = ring.index((g0 + c) % STAGES)
                kb = k_sl.permute((1, 0)).load(dot_b_qk)
                s = mma_v2(qa, kb, s)

            # ---- online softmax (masks only where some key is invisible to some row)
            need_mask = n0 + BLOCK_N - 1 > q_first
            if WINDOW > 0:
                need_mask = need_mask | (n0 <= q_last - WINDOW)
            if need_mask:
                offs_n = n0 + gl.arange(0, BLOCK_N, layout=col_l)
                valid = gl.expand_dims(offs_n, 0) <= gl.expand_dims(qpos, 1)
                if WINDOW > 0:
                    valid = valid & ((gl.expand_dims(qpos, 1) - gl.expand_dims(offs_n, 0)) < WINDOW)
                s = gl.where(valid, s, float("-inf"))
            m_new = gl.maximum(m_i, gl.max(s, axis=1) * qk_scale)
            m_use = gl.where(m_new == float("-inf"), 0.0, m_new)
            alpha_r = gl.exp2(m_i - m_use)
            alpha = gl.expand_dims(alpha_r, 1)
            p = gl.exp2(s * qk_scale - gl.expand_dims(m_use, 1))
            l_i = l_i * alpha_r + gl.sum(p, axis=1)
            m_i = m_new
            acc0 = acc0 * alpha
            acc1 = acc1 * alpha
            if NC > 2:
                acc2 = acc2 * alpha
                acc3 = acc3 * alpha
            if NC > 4:
                acc4 = acc4 * alpha
                acc5 = acc5 * alpha
                acc6 = acc6 * alpha
                acc7 = acc7 * alpha
            if WN > 1:   # P rows are needed by all WN warps of a warp row: exchange through shared memory
                p_smem.store(p.to(VC.dtype.element_ty))
                gl.barrier()
                pa = p_smem.load(dot_a_pv)
            else:        # each warp owns full S rows: P stays in registers
                pa = gl.convert_layout(p.to(VC.dtype.element_ty), dot_a_pv)

            # ---- O[:, c*CD +: CD] += P V[:, c*CD +: CD] over NC V chunks
            for c in gl.static_range(NC):
                cp.wait_group(L - 1)
                gl.barrier()
                _g4_v4_step_issue(ring, g0, k_base, v_base, r_cur, ok_cur, r_nxt, ok_nxt, NC + c + L, NC, CD,
                                  STAGES, STATIC_SLOTS, blk)
                if STATIC_SLOTS:
                    v_sl = ring.index((NC + c) % STAGES)
                else:
                    v_sl = ring.index((g0 + NC + c) % STAGES)
                vb = v_sl.load(dot_b_pv)
                if c == 0:
                    acc0 = mma_v2(pa, vb, acc0)
                if c == 1:
                    acc1 = mma_v2(pa, vb, acc1)
                if c == 2:
                    acc2 = mma_v2(pa, vb, acc2)
                if c == 3:
                    acc3 = mma_v2(pa, vb, acc3)
                if c == 4:
                    acc4 = mma_v2(pa, vb, acc4)
                if c == 5:
                    acc5 = mma_v2(pa, vb, acc5)
                if c == 6:
                    acc6 = mma_v2(pa, vb, acc6)
                if c == 7:
                    acc7 = mma_v2(pa, vb, acc7)
            r_cur = r_nxt
            ok_cur = ok_nxt
        cp.wait_group(0)

        t = gl.minimum(offs_m // G, T - 1)
        head = kvh * G + offs_m % G
        inv = gl.expand_dims(1.0 / gl.where(l_i > 0.0, l_i, 1.0), 1)
        o_rows = Out + gl.expand_dims((q0 + t) * stride_ot + head * stride_oh, 1)
        row_ok = gl.expand_dims(offs_m < T * G, 1)
        for c in gl.static_range(NC):
            offs_d = c * CD + gl.arange(0, CD, layout=col_l)
            st_msk = row_ok & gl.expand_dims(offs_d < HEAD_DIM, 0)
            if c == 0:
                o = acc0
            if c == 1:
                o = acc1
            if c == 2:
                o = acc2
            if c == 3:
                o = acc3
            if c == 4:
                o = acc4
            if c == 5:
                o = acc5
            if c == 6:
                o = acc6
            if c == 7:
                o = acc7
            gl.store(o_rows + gl.expand_dims(offs_d, 0), (o * inv).to(Out.dtype.element_ty), mask=st_msk)
# --- v4 kernel end ---


# ------------------------------------------------------------------------------------------------------------- host

def work_items(qlens, group: int, block_m: int) -> list[tuple[int, int]]:
    """(request, row block) items, latest row block first (longest causal prefix first; stable for ties) - the
    same order as the serving plan (``Plan.work`` in src/g4bench/patches/prefill_attn_g4.py)."""
    items = []
    for req, T in enumerate(qlens):
        if T <= 0:
            continue
        n_mb = -(-T * group // block_m)
        items.extend((mb * block_m // group, req, mb) for mb in range(n_mb))
    items.sort(key=lambda x: -x[0])
    return [(req, mb) for _, req, mb in items]


def work_table(qlens, group: int, block_m: int, device) -> tuple[torch.Tensor, int]:
    items = work_items(qlens, group, block_m)
    flat = [x for it in items for x in it]
    return torch.tensor(flat or [0, 0], dtype=torch.int32, device=device), len(items)


def prefill_v4(q, kc, vc, out, bt, cu, seq, work, n_work: int, v: V4Variant, window: int = 0, scale: float = 1.0,
               paged: bool = True):
    """Varlen causal(/window) prefill: q/out [T_total, H, D]; requests r = [cu[r], cu[r+1]) with seq[r] keys
    (context + q_len). paged: kc/vc [num_blocks, block_size, KVH, D] (vLLM's views), bt [R, max_blocks] int32.
    Contiguous (paged=False): kc/vc [S_total, KVH, D] and bt [R, 1] = the request's first KV row. K and V must
    share strides. ``work`` from ``work_table`` (same block_m and group)."""
    if gluon is None:
        raise RuntimeError(f"gluon unavailable: {GLUON_ERROR}")
    T, H, D = q.shape
    if paged:
        assert kc.dim() == 4
        num_kv, bs = kc.shape[2], kc.shape[1]
        stride_kb, stride_ks, stride_kh = kc.stride(0), kc.stride(1), kc.stride(2)
        same = vc.shape == kc.shape and vc.stride()[:3] == kc.stride()[:3]
    else:
        assert kc.dim() == 3
        num_kv, bs = kc.shape[1], 1
        stride_kb, stride_ks, stride_kh = 0, kc.stride(0), kc.stride(1)
        same = vc.shape == kc.shape and vc.stride()[:2] == kc.stride()[:2]
    assert same, "v4 needs K and V with identical shapes and strides"
    assert H % num_kv == 0 and kc.shape[-1] == D and q.stride(2) == 1 and out.stride(2) == 1
    assert kc.stride(-1) == 1 and vc.stride(-1) == 1
    assert kc.dtype == vc.dtype == q.dtype and q.dtype in (torch.bfloat16, torch.float16)
    assert max(T * q.stride(0), T * out.stride(0)) < 2 ** 31  # 32-bit q/out address math
    G = H // num_kv
    err = fit_error(v, D, G)
    assert err is None, f"{v.name}: {err}"
    if n_work == 0:
        return out
    _g4_pfa_v4_fwd[(n_work, num_kv)](
        q, kc, vc, out, bt, cu, seq, work, float(scale) * LOG2E,
        q.stride(0), q.stride(1), stride_kb, stride_ks, stride_kh, out.stride(0), out.stride(1), bt.stride(0),
        G=G, HEAD_DIM=D, WINDOW=int(window), BLOCK_SIZE=int(bs), PAGED=bool(paged), **launch_meta(v, D),
    )
    return out


def reference_attention(q, k, v, start: int, scale: float = 1.0, window: int = 0) -> torch.Tensor:
    """fp32 torch reference: q [T, H, D] at positions [start, start+T) over k, v [>= start+T, KVH, D]."""
    T, H, _ = q.shape
    S = start + T
    g = H // k.shape[1]
    kb = k[:S].float().repeat_interleave(g, dim=1)
    vb = v[:S].float().repeat_interleave(g, dim=1)
    s = torch.einsum("thd,shd->hts", q.float(), kb) * scale
    qpos = start + torch.arange(T, device=q.device)
    kpos = torch.arange(S, device=q.device)
    mask = kpos[None, :] <= qpos[:, None]
    if window > 0:
        mask &= (qpos[:, None] - kpos[None, :]) < window
    s = s.masked_fill(~mask[None], float("-inf"))
    return torch.einsum("hts,shd->thd", torch.softmax(s, dim=-1), vb)
