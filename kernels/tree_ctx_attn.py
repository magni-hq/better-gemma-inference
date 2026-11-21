"""Kernel lab: packed-head split-K tree verify attention for long contexts (Gluon, sm_120), "tva".

Same problem, inputs and semantics as kernels/tree_verify_attn.py (read its docstring): one decode-verify batch of R
requests, request r has T_r tree nodes = query rows cu_q[r]:cu_q[r+1], their K/V already in the paged cache at
ctx_r + i, row i attends to the committed context [0, ctx_r) (window by position ctx_r + depth_i) plus its ancestors'
tree keys (bitmask). MASK = 0 is the chain special case used by chain verify: depth_i = i and the tree keys visible to
node i are k <= i (causal), so neither Depth nor Anc is read.

Why a new kernel: the Triton tree kernel (`_tree_attn_partial`) runs at ~40-60 TFLOPS on the global layers at 8K
(e.g. 251 us for a 55-node tree, D-112 / sweep `...-11f5c0`): with head_dim 512 its row blocks are 16-32 rows, so the
whole 8K context is re-read 30-60 times from L2 and the MMAs are tiny. This kernel reuses the prefill v4 machinery
(kernels/prefill_attn_v4.py, 260 TFLOPS on the same layer): Q tile (BLOCK_M packed (node, head) rows, node-major,
row = node * G + g) resident in shared memory, K and V streamed through one cp.async ring of [BLOCK_N, CD] column
chunks continuously across tiles, mma_v2 with NC column-chunk accumulators, P via shared memory when WN > 1.

Work split: program = (row block, split, request * KV head). The context [lo, ctx) is cut into S ranges of whole
BLOCK_N tiles (at least min_per tokens each, computed on the device, so a CUDA-graph-baked S degrades gracefully on
short contexts); split S - 1 additionally walks the request's tree keys [ctx, ctx + T) with the ancestor (or causal)
mask - every program walks ONE tile sequence (context tiles, then tree tiles) through the same ring. S == 1: DIRECT
(one program per row block writes the normalised output). S > 1: each program writes unnormalised fp32 (acc, m, l)
partials and bumps a per-(request, KV head, row block) counter; the last to arrive merges the S partials with a
log-sum-exp reduction and resets the counter (one launch, CUDA-graph safe, as `_tree_attn_partial`).
Masks: context tiles only at the split tail and (sliding) the window edge; tree tiles always. Online softmax in exp2
with fp32 accumulators, P cast to the KV dtype for the PV MMA (as vLLM's kernel) -> exact up to FP reduction order.

The text between the "tva kernel" markers is copied verbatim into src/g4bench/patches/tree_spec.py (the serving
runtime cannot import kernels/); tests/test_patch_tree_spec.py checks the two copies are identical.
"""

from __future__ import annotations

from typing import NamedTuple

try:
    import torch
except Exception:  # noqa: BLE001
    torch = None

LOG2E = 1.4426950408889634
SMEM_LIMIT = 101376  # sm_120 max dynamic shared memory per block (99 KB)
SMEM_MARGIN = 1024

try:  # Gluon (Triton >= 3.5)
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
    from triton.experimental.gluon.language.nvidia.ampere import mma_v2
    GLUON_ERROR = None
except Exception as e:  # noqa: BLE001
    gluon = gl = cp = mma_v2 = None
    GLUON_ERROR = repr(e)[:300]


class TvaVariant(NamedTuple):
    name: str
    block_m: int     # packed (node, head) rows per program == 16 * wm
    block_n: int     # KV tokens per tile
    chunk: int       # CD: head-dim columns per ring chunk
    wm: int
    wn: int
    stages: int
    kw_qk: int = 8
    kw_pv: int = 2

    @property
    def warps(self) -> int:
        return self.wm * self.wn


def _v(name, bm, bn, cd, wm, wn, stages):
    return TvaVariant(name, bm, bn, cd, wm, wn, stages)


GLOBAL_VARIANTS = {v.name: v for v in [
    _v("t_m64_n64_c64_w4x2_s3", 64, 64, 64, 4, 2, 3),    # = v4's best global prefill tile (96K smem)
    _v("t_m64_n64_c64_w4x2_s2", 64, 64, 64, 4, 2, 2),
    _v("t_m64_n32_c64_w4x2_s4", 64, 32, 64, 4, 2, 4),
    _v("t_m64_n32_c64_w4x2_s6", 64, 32, 64, 4, 2, 6),    # deeper copy pipeline (92K)
    _v("t_m32_n64_c64_w2x2_s6", 32, 64, 64, 2, 2, 6),    # 84K
    _v("t_m32_n64_c64_w2x2_s4", 32, 64, 64, 2, 2, 4),    # small row blocks (chains, few nodes): less padding
    _v("t_m32_n32_c64_w2x2_s4", 32, 32, 64, 2, 2, 4),
    _v("t_m16_n64_c64_w1x4_s4", 16, 64, 64, 1, 4, 4),    # one node per row block (vLLM-like packing)
]}
SLIDING_VARIANTS = {v.name: v for v in [
    _v("t_m64_n64_c64_w4x1_s4", 64, 64, 64, 4, 1, 4),    # = v4's sliding prefill tiles
    _v("t_m64_n32_c64_w4x1_s4", 64, 32, 64, 4, 1, 4),
    _v("t_m32_n32_c64_w2x1_s4", 32, 32, 64, 2, 1, 4),
    _v("t_m32_n64_c64_w2x2_s4", 32, 64, 64, 2, 2, 4),
    _v("t_m16_n64_c64_w1x4_s4", 16, 64, 64, 1, 4, 4),
    _v("t_m16_n64_c64_w1x4_s8", 16, 64, 64, 1, 4, 8),
    _v("t_m16_n32_c64_w1x2_s8", 16, 32, 64, 1, 2, 8),
]}


def variants_for(head_dim: int) -> dict:
    return GLOBAL_VARIANTS if head_dim == 512 else SLIDING_VARIANTS


def smem_bytes(v, head_dim: int, elt: int = 2) -> int:
    p_x = v.block_m * v.block_n * elt if v.wn > 1 else 0
    return v.block_m * head_dim * elt + v.stages * v.block_n * v.chunk * elt + p_x


def fit_error(v, head_dim: int, group: int) -> str | None:
    """None if variant ``v`` can run this layer shape, else why not (mirrors prefill_attn_v4.fit_error; the tree
    kernel's row blocks may split a node's G heads, so block_m need not be a multiple of G)."""
    if head_dim <= 0 or head_dim & (head_dim - 1):
        return f"head_dim {head_dim} not a power of two"
    if v.chunk <= 0 or head_dim % v.chunk:
        return f"chunk {v.chunk} does not divide head_dim {head_dim}"
    nc = head_dim // v.chunk
    if nc not in (2, 4, 8):
        return f"{nc} head-dim chunks (supported: 2, 4, 8 accumulators)"
    if v.block_m != 16 * v.wm:
        return "block_m must be 16 * wm"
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
    nc = head_dim // v.chunk
    tpc = min(32, v.chunk // 8)
    p_row = v.block_n * 2
    p_pp = 1 if p_row >= 128 else 128 // p_row
    return dict(BLOCK_M=v.block_m, BLOCK_N=v.block_n, CD=v.chunk, NC=nc, STAGES=v.stages,
                STATIC_SLOTS=(2 * nc) % v.stages == 0, WM=v.wm, WN=v.wn, NW=v.wm * v.wn, TPR=32 // tpc, TPC=tpc,
                KW_QK=v.kw_qk, KW_PV=v.kw_pv, P_PP=p_pp, P_MP=8 // p_pp, num_warps=v.wm * v.wn)


# --- tva kernel begin (identical in kernels/tree_ctx_attn.py and src/g4bench/patches/tree_spec.py) ---
if gluon is not None:
    @gluon.jit
    def _g4_tva_rows(bt_row, n0, n_hi, stride_kb, stride_ks,
                     ROWS: gl.constexpr, BLOCK_SIZE: gl.constexpr, lay: gl.constexpr):
        """int64 offsets (relative to the KV head base) of paged KV rows [n0, n0 + ROWS) and validity (< n_hi)."""
        offs_n = n0 + gl.arange(0, ROWS, layout=lay)
        ok = offs_n < n_hi
        page = gl.load(bt_row + offs_n // BLOCK_SIZE, mask=ok, other=0).to(gl.int64)
        row = page * stride_kb + (offs_n % BLOCK_SIZE).to(gl.int64) * stride_ks
        return row, ok

    @gluon.jit
    def _g4_tva_tile(t, n_ct, c_start, c_end, ctx, tree_hi, BLOCK_N: gl.constexpr):
        """(first key, key end) of tile t of a program's sequence: context tiles, then tree tiles."""
        is_tr = (t >= n_ct).to(gl.int32)
        n0 = (1 - is_tr) * (c_start + t * BLOCK_N) + is_tr * (ctx + (t - n_ct) * BLOCK_N)
        hi = (1 - is_tr) * c_end + is_tr * tree_hi
        return n0, hi

    @gluon.jit
    def _g4_tva_issue(dst, k_base, v_base, rows, ok, C2: gl.constexpr, NC: gl.constexpr, CD: gl.constexpr,
                      blk: gl.constexpr):
        offs_d = gl.arange(0, CD, layout=gl.SliceLayout(0, blk))
        msk = gl.expand_dims(ok, 1) & gl.expand_dims(offs_d < CD, 0)
        if C2 < NC:
            ptrs = k_base + gl.expand_dims(rows, 1) + gl.expand_dims(C2 * CD + offs_d, 0)
        else:
            ptrs = v_base + gl.expand_dims(rows, 1) + gl.expand_dims((C2 - NC) * CD + offs_d, 0)
        cp.async_load(dst, ptrs, mask=msk)
        cp.commit_group()

    @gluon.jit
    def _g4_tva_step_issue(ring, g0, k_base, v_base, r_cur, ok_cur, r_nxt, ok_nxt, C2: gl.constexpr,
                           NC: gl.constexpr, CD: gl.constexpr, STAGES: gl.constexpr, STATIC_SLOTS: gl.constexpr,
                           blk: gl.constexpr):
        if STATIC_SLOTS:
            dst = ring.index(C2 % STAGES)
        else:
            dst = ring.index((g0 + C2) % STAGES)
        if C2 < 2 * NC:
            _g4_tva_issue(dst, k_base, v_base, r_cur, ok_cur, C2, NC, CD, blk)
        else:
            _g4_tva_issue(dst, k_base, v_base, r_nxt, ok_nxt, C2 - 2 * NC, NC, CD, blk)

    @gluon.jit
    def _g4_tva_pick(c: gl.constexpr, a0, a1, a2, a3, a4, a5, a6, a7):
        if c == 0:
            o = a0
        if c == 1:
            o = a1
        if c == 2:
            o = a2
        if c == 3:
            o = a3
        if c == 4:
            o = a4
        if c == 5:
            o = a5
        if c == 6:
            o = a6
        if c == 7:
            o = a7
        return o

    @gluon.jit
    def _g4_tva_fwd(
        Q, KC, VC, Out, BT, SEQ, CU, Depth, Anc, PartAcc, PartM, PartL, Counter,
        qk_scale, num_splits, min_per,
        stride_qt, stride_qh, stride_kb, stride_ks, stride_kh, stride_ot, stride_oh, stride_bt, stride_anc,
        stride_pa_bh, stride_pa_s, stride_pa_r, stride_pm_bh, stride_pm_s,
        KVH: gl.constexpr, G: gl.constexpr, HEAD_DIM: gl.constexpr, WINDOW: gl.constexpr,
        BLOCK_SIZE: gl.constexpr, MASK: gl.constexpr, HAS_TREE: gl.constexpr, DIRECT: gl.constexpr,
        BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, CD: gl.constexpr, NC: gl.constexpr,
        STAGES: gl.constexpr, STATIC_SLOTS: gl.constexpr, WM: gl.constexpr, WN: gl.constexpr, NW: gl.constexpr,
        TPR: gl.constexpr, TPC: gl.constexpr, KW_QK: gl.constexpr, KW_PV: gl.constexpr,
        P_PP: gl.constexpr, P_MP: gl.constexpr,
    ):
        """Packed-head split-K tree verify attention (see kernels/tree_ctx_attn.py). Program = (row block, split,
        request * KVH + KV head). MASK 1: ancestor bitmask (Depth, Anc); MASK 0: causal chain (depth = node)."""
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

        mb = gl.program_id(0)
        split = gl.program_id(1)
        bh = gl.program_id(2)
        r = bh // KVH
        kvh = bh % KVH
        q0 = gl.load(CU + r)
        T = gl.load(CU + r + 1) - q0
        seq_len = gl.load(SEQ + r)
        ctx = gl.maximum(seq_len - T, 0)        # clamp: CUDA-graph capture metadata
        rows = T * G
        if mb * BLOCK_M >= rows:
            return
        # ---- per-row metadata (padded rows duplicate the block's last valid row; never stored)
        offs_m = mb * BLOCK_M + gl.arange(0, BLOCK_M, layout=row_l)
        row_ok = offs_m < rows
        node = gl.minimum(offs_m // G, T - 1)
        if MASK == 1:
            depth = gl.load(Depth + q0 + node)
        else:
            depth = node
        qpos = ctx + depth
        # ---- this program's key ranges
        if WINDOW > 0:
            dmin = gl.min(depth, axis=0)
            dmax = gl.max(depth, axis=0)
            lo = gl.maximum(ctx + dmin - WINDOW + 1, 0)
        else:
            dmax = gl.max(depth, axis=0)
            lo = ctx * 0
        span = gl.maximum(ctx - lo, 0)
        # the tree tiles ride on the last split: count them in the balance so it gets fewer context tiles
        tree_tok = ((T + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        if not HAS_TREE:
            tree_tok = tree_tok * 0
        per = gl.maximum((span + tree_tok + num_splits - 1) // num_splits, min_per)
        per = ((per + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        c_start = gl.minimum(lo + split * per, ctx)
        c_end = gl.minimum(c_start + per, ctx)
        n_ct = (c_end - c_start + BLOCK_N - 1) // BLOCK_N
        t_end = T * (split == num_splits - 1).to(gl.int32)
        if not HAS_TREE:
            t_end = t_end * 0
        tree_hi = ctx + t_end
        n_tiles = n_ct + (t_end + BLOCK_N - 1) // BLOCK_N

        q_smem = gl.allocate_shared_memory(Q.dtype.element_ty, [BLOCK_M, HEAD_DIM], smem_l)
        ring = gl.allocate_shared_memory(KC.dtype.element_ty, [STAGES, BLOCK_N, CD], smem_l)
        offs_qr = mb * BLOCK_M + gl.arange(0, BLOCK_M, layout=nrow_l)
        q_row = (q0 + offs_qr // G) * stride_qt + (kvh * G + offs_qr % G) * stride_qh
        offs_qd = gl.arange(0, CD, layout=gl.SliceLayout(0, blk))
        q_msk = gl.expand_dims(offs_qr < rows, 1) & gl.expand_dims(offs_qd < CD, 0)
        for i in gl.static_range(NC):
            cp.async_load(q_smem.slice(i * CD, CD, dim=1),
                          Q + gl.expand_dims(q_row, 1) + gl.expand_dims(i * CD + offs_qd, 0), mask=q_msk)
        cp.commit_group()

        bt_row = BT + r.to(gl.int64) * stride_bt
        k_base = KC + kvh * stride_kh
        v_base = VC + kvh * stride_kh
        n0c, hic = _g4_tva_tile(n_ct * 0, n_ct, c_start, c_end, ctx, tree_hi, BLOCK_N)
        r_cur, ok_cur = _g4_tva_rows(bt_row, n0c, hic, stride_kb, stride_ks, BLOCK_N, BLOCK_SIZE, nrow_l)
        for c in gl.static_range(L):
            _g4_tva_issue(ring.index(c), k_base, v_base, r_cur, ok_cur, c, NC, CD, blk)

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

        for t in range(0, n_tiles):
            g0 = t * (2 * NC)
            n0, hi = _g4_tva_tile(t, n_ct, c_start, c_end, ctx, tree_hi, BLOCK_N)
            n0n, hin = _g4_tva_tile(t + 1, n_ct, c_start, c_end, ctx, tree_hi, BLOCK_N)
            r_nxt, ok_nxt = _g4_tva_rows(bt_row, n0n, hin, stride_kb, stride_ks, BLOCK_N, BLOCK_SIZE, nrow_l)
            s = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mma)
            for c in gl.static_range(NC):
                cp.wait_group(L - 1)
                gl.barrier()
                _g4_tva_step_issue(ring, g0, k_base, v_base, r_cur, ok_cur, r_nxt, ok_nxt, c + L, NC, CD,
                                   STAGES, STATIC_SLOTS, blk)
                qa = q_smem.slice(c * CD, CD, dim=1).load(dot_a_qk)
                if STATIC_SLOTS:
                    k_sl = ring.index(c % STAGES)
                else:
                    k_sl = ring.index((g0 + c) % STAGES)
                kb = k_sl.permute((1, 0)).load(dot_b_qk)
                s = mma_v2(qa, kb, s)

            # ---- masks: tree tiles always; context tiles at the split tail / window edge only
            offs_n = n0 + gl.arange(0, BLOCK_N, layout=col_l)
            if t >= n_ct:
                kk = offs_n - ctx
                if MASK == 1:
                    word = gl.load(Anc + gl.expand_dims((q0 + node) * stride_anc, 1)
                                   + gl.expand_dims(kk // 32, 0),
                                   mask=gl.expand_dims(offs_n < hi, 0) & gl.expand_dims(row_ok, 1), other=0)
                    vis = ((word >> gl.expand_dims(kk % 32, 0)) & 1) != 0
                else:
                    vis = gl.expand_dims(kk, 0) <= gl.expand_dims(node, 1)
                vis = vis & gl.expand_dims(offs_n < hi, 0)
                s = gl.where(vis, s, float("-inf"))
            else:
                need = n0 + BLOCK_N > hi
                if WINDOW > 0:
                    need = need | (ctx + dmax - n0 >= WINDOW)
                if need:
                    vis = gl.expand_dims(offs_n < hi, 0)
                    if WINDOW > 0:
                        vis = vis & ((gl.expand_dims(qpos, 1) - gl.expand_dims(offs_n, 0)) < WINDOW)
                    s = gl.where(vis, s, float("-inf"))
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
            if WN > 1:
                p_smem.store(p.to(VC.dtype.element_ty))
                gl.barrier()
                pa = p_smem.load(dot_a_pv)
            else:
                pa = gl.convert_layout(p.to(VC.dtype.element_ty), dot_a_pv)
            for c in gl.static_range(NC):
                cp.wait_group(L - 1)
                gl.barrier()
                _g4_tva_step_issue(ring, g0, k_base, v_base, r_cur, ok_cur, r_nxt, ok_nxt, NC + c + L, NC, CD,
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

        head = kvh * G + offs_m % G
        o_rows = Out + gl.expand_dims((q0 + node) * stride_ot + head * stride_oh, 1)
        rmask = gl.expand_dims(row_ok, 1)
        if DIRECT:
            inv = gl.expand_dims(1.0 / gl.where(l_i > 0.0, l_i, 1.0), 1)
            for c in gl.static_range(NC):
                offs_d = c * CD + gl.arange(0, CD, layout=col_l)
                o = _g4_tva_pick(c, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7)
                gl.store(o_rows + gl.expand_dims(offs_d, 0), (o * inv).to(Out.dtype.element_ty),
                         mask=rmask & gl.expand_dims(offs_d < HEAD_DIM, 0))
        else:
            pa_base = PartAcc + bh.to(gl.int64) * stride_pa_bh
            pa_rows = gl.expand_dims(offs_m.to(gl.int64) * stride_pa_r, 1)
            pm = PartM + bh.to(gl.int64) * stride_pm_bh + offs_m
            pl = PartL + bh.to(gl.int64) * stride_pm_bh + offs_m
            live = rmask & gl.expand_dims(l_i > 0.0, 1)   # empty rows skip the acc store (merge skips the load)
            for c in gl.static_range(NC):
                offs_d = c * CD + gl.arange(0, CD, layout=col_l)
                o = _g4_tva_pick(c, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7)
                gl.store(pa_base + split * stride_pa_s + pa_rows + gl.expand_dims(offs_d, 0), o,
                         mask=live & gl.expand_dims(offs_d < HEAD_DIM, 0))
            gl.store(pm + split * stride_pm_s, m_i, mask=row_ok)
            gl.store(pl + split * stride_pm_s, l_i, mask=row_ok)
            # last-arriving split merges (barrier: every warp's partial stores precede the release)
            gl.barrier()
            cidx = bh * gl.num_programs(0) + mb
            prev = gl.atomic_add(Counter + cidx, 1, sem="acq_rel")
            gl.barrier()
            if prev == num_splits - 1:
                m_max = gl.full([BLOCK_M], float("-inf"), gl.float32, row_l)
                for sp in range(0, num_splits):
                    m_max = gl.maximum(m_max, gl.load(pm + sp * stride_pm_s, mask=row_ok, other=float("-inf")))
                m_ref = gl.where(m_max == float("-inf"), 0.0, m_max)
                l_tot = gl.zeros([BLOCK_M], gl.float32, row_l)
                for sp in range(0, num_splits):
                    m_s = gl.load(pm + sp * stride_pm_s, mask=row_ok, other=float("-inf"))
                    l_tot += gl.load(pl + sp * stride_pm_s, mask=row_ok, other=0.0) * gl.exp2(m_s - m_ref)
                inv = gl.expand_dims(1.0 / gl.where(l_tot > 0.0, l_tot, 1.0), 1)
                for c in gl.static_range(NC):
                    offs_d = c * CD + gl.arange(0, CD, layout=col_l)
                    o = gl.zeros([BLOCK_M, CD], gl.float32, mma)
                    for sp in range(0, num_splits):
                        m_s = gl.load(pm + sp * stride_pm_s, mask=row_ok, other=float("-inf"))
                        l_s = gl.load(pl + sp * stride_pm_s, mask=row_ok, other=0.0)
                        w = gl.expand_dims(gl.exp2(m_s - m_ref), 1)
                        o += gl.load(pa_base + sp * stride_pa_s + pa_rows + gl.expand_dims(offs_d, 0),
                                     mask=rmask & gl.expand_dims(l_s > 0.0, 1), other=0.0) * w
                    gl.store(o_rows + gl.expand_dims(offs_d, 0), (o * inv).to(Out.dtype.element_ty),
                             mask=rmask & gl.expand_dims(offs_d < HEAD_DIM, 0))
                gl.atomic_xchg(Counter + cidx, 0)
# --- tva kernel end ---


# ------------------------------------------------------------------------------------------------------------- host
def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def rows_padded(max_nodes: int, group: int, v) -> int:
    return cdiv(max_nodes * group, v.block_m) * v.block_m


def alloc_workspace(num_reqs: int, num_kv_heads: int, num_splits: int, max_nodes: int, group: int, head_dim: int,
                    v, device):
    """(part_acc [R*KVH, S, rows_pad, D], part_m / part_l [R*KVH, S, rows_pad] fp32, counters int32 zeros
    [R*KVH * row blocks]); None for DIRECT (S == 1). The kernel leaves the counters at zero."""
    if num_splits <= 1:
        return None
    rp = rows_padded(max_nodes, group, v)
    bh = num_reqs * num_kv_heads
    return (torch.empty((bh, num_splits, rp, head_dim), dtype=torch.float32, device=device),
            torch.empty((bh, num_splits, rp), dtype=torch.float32, device=device),
            torch.empty((bh, num_splits, rp), dtype=torch.float32, device=device),
            torch.zeros(bh * cdiv(max_nodes * group, v.block_m), dtype=torch.int32, device=device))


def tva_attention(q, key_cache, value_cache, block_table, seq_lens, cu_q, depth, anc, out, scale: float,
                  window: int, max_nodes: int, num_splits: int, v, workspace=None, min_split_tokens: int = 0,
                  mask: int = 1, has_tree: bool = True):
    """Same contract as kernels/tree_verify_attn.tree_verify_attention (q / out [rows, H, D]; caches [num_blocks,
    block_size, KVH, D], K and V with identical strides). mask=0: causal chain (depth / anc ignored, may be None).
    num_splits = S context splits (the tree keys ride on split S - 1); S == 1 is DIRECT."""
    if gluon is None:
        raise RuntimeError(f"gluon unavailable: {GLUON_ERROR}")
    rows_total, H, D = q.shape
    R = block_table.shape[0]
    bs, KVH = key_cache.shape[1], key_cache.shape[2]
    assert value_cache.shape == key_cache.shape and value_cache.stride()[:3] == key_cache.stride()[:3]
    assert H % KVH == 0 and q.stride(2) == 1 and out.stride(2) == 1 and key_cache.stride(3) == 1
    assert window == 0 or window > max_nodes
    G = H // KVH
    err = fit_error(v, D, G)
    assert err is None, f"{v.name}: {err}"
    n_mb = cdiv(max_nodes * G, v.block_m)
    direct = num_splits <= 1
    if depth is None:
        depth = cu_q
    if anc is None:
        anc = cu_q.view(-1, 1)
    if direct:
        pa = pm = pl = cnt = out
        spa, spm = (0, 0, 0), (0, 0)
    else:
        assert workspace is not None, "split mode needs alloc_workspace(...)"
        pa, pm, pl, cnt = workspace
        assert pa.shape[1] >= num_splits and pa.shape[2] >= n_mb * v.block_m and pa.shape[0] >= R * KVH
        spa = (pa.stride(0), pa.stride(1), pa.stride(2))
        spm = (pm.stride(0), pm.stride(1))
    _g4_tva_fwd[(n_mb, max(1, num_splits), R * KVH)](
        q, key_cache, value_cache, out, block_table, seq_lens, cu_q, depth, anc, pa, pm, pl, cnt,
        float(scale) * LOG2E, int(max(1, num_splits)), int(min_split_tokens),
        q.stride(0), q.stride(1), key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        out.stride(0), out.stride(1), block_table.stride(0), anc.stride(0),
        spa[0], spa[1], spa[2], spm[0], spm[1],
        KVH=KVH, G=G, HEAD_DIM=D, WINDOW=int(window), BLOCK_SIZE=int(bs), MASK=int(mask),
        HAS_TREE=bool(has_tree), DIRECT=direct, **launch_meta(v, D),
    )
    return out
