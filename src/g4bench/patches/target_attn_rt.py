"""Target chain-verify attention, stream-K ("tsk"): the tva kernel's tile machinery with balanced work.

Problem (as G4_TVA_CHAIN's tva launch, MASK 0): R requests, request r has T_r query rows cu_q[r]:cu_q[r+1] (chain
verify, causal: row i sits at position ctx_r + i, ctx_r = seq_r - T_r), BF16 paged K/V [pages, block, KVH, D] (K and
V views with identical strides), G = H / KVH query heads per KV head packed node-major into BLOCK_M-row blocks
(row = node * G + g, as tva). Window W > 0: row at qpos sees keys k with qpos - k < W.

Why: tva's work split is (row block, split, request x KV head) with S splits per segment and a last-arriving merge of
the S partials inside the kernel. At the served chain shapes the global (full) layer has only 48 segments at 16
requests (16 x 3 row blocks of 64) -> 144 programs on 188 SMs (one 96 KB program per SM), and the in-kernel merge
reads S x 128 KB on one SM at the tail. Here the whole batch is one list of work units (segment = (request, KV head,
row block); unit = one BLOCK_N key tile of that segment), cut into P equal contiguous ranges (P = a multiple of the
SM count: every SM gets the same number of tiles). A program walks its range segment by segment with the tva inner
loop (Q block in shared memory, K and V chunks through one cp.async ring, mma_v2, online softmax in exp2). A segment
wholly inside one program is written normalised (DIRECT); a segment cut by program boundaries leaves fp32 (acc, m, l)
partials in one of the program's two slots (0: its first segment, 1: its last), and a small merge kernel combines
them (one program per (segment, 64-column chunk), all SMs). Everything (unit prefix sums, ranges, slots) is computed
on the device from cu_q / seq_lens, so one CUDA-graph capture per (R, max_q) serves any context lengths.

Numerics: same math as tva (fp32 accumulation, P cast to BF16 for the PV MMA); only the reduction order differs.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # noqa: BLE001
    triton = tl = None

LOG2E = 1.4426950408889634
SMEM_LIMIT = 101376
gluon = gl = cp = mma_v2 = None
GLUON_ERROR = "not imported"
if triton is not None:
    try:
        from triton.experimental import gluon
        from triton.experimental.gluon import language as gl
        from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
        from triton.experimental.gluon.language.nvidia.ampere import mma_v2
        GLUON_ERROR = None
    except Exception as _e:  # noqa: BLE001
        gluon = gl = cp = mma_v2 = None
        GLUON_ERROR = repr(_e)[:300]


class TskConfig(NamedTuple):
    block_m: int
    block_n: int
    chunk: int
    wm: int
    wn: int
    stages: int
    progs_per_sm: int = 1
    sms: int = 188

    @property
    def progs(self) -> int:
        return self.progs_per_sm * self.sms

    def __str__(self):
        return (f"tsk_m{self.block_m}_n{self.block_n}_c{self.chunk}_w{self.wm}x{self.wn}_s{self.stages}"
                f"_p{self.progs_per_sm}")


# (block_m, block_n, chunk, wm, wn, stages) = the tva variant tables (kernels/tree_ctx_attn.py)
TILES = {
    "full": [(64, 64, 64, 4, 2, 3), (64, 32, 64, 4, 2, 4), (64, 32, 64, 4, 2, 6), (32, 64, 64, 2, 2, 6),
             (32, 64, 64, 2, 2, 4), (16, 64, 64, 1, 4, 4)],
    "sliding": [(32, 64, 64, 2, 2, 4), (64, 32, 64, 4, 1, 4), (32, 32, 64, 2, 1, 4), (16, 64, 64, 1, 4, 8),
                (16, 32, 64, 1, 2, 8), (16, 64, 64, 1, 4, 4)],
}


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def smem_bytes(cfg: TskConfig, head_dim: int) -> int:
    p_x = cfg.block_m * cfg.block_n * 2 if cfg.wn > 1 else 0
    return cfg.block_m * head_dim * 2 + cfg.stages * cfg.block_n * cfg.chunk * 2 + p_x


def fit_error(cfg: TskConfig, head_dim: int) -> str | None:
    nc = head_dim // cfg.chunk
    if head_dim % cfg.chunk or nc not in (2, 4, 8):
        return f"{nc} chunks"
    if cfg.block_m != 16 * cfg.wm:
        return "block_m != 16 * wm"
    if cfg.block_n % 16 or cfg.block_n % (8 * cfg.wn) or cfg.chunk % (8 * cfg.wn) or cfg.chunk % 32:
        return "tile / warp grid"
    rows = (32 // (cfg.chunk // 8)) * cfg.wm * cfg.wn
    if rows > cfg.block_n or rows > cfg.block_m:
        return "cp.async rows"
    if not 2 <= cfg.stages <= 2 * nc:
        return "stages"
    if smem_bytes(cfg, head_dim) + 1024 > SMEM_LIMIT:
        return "smem"
    return None


def launch_meta(cfg: TskConfig, head_dim: int) -> dict:
    nc = head_dim // cfg.chunk
    tpc = min(32, cfg.chunk // 8)
    p_row = cfg.block_n * 2
    p_pp = 1 if p_row >= 128 else 128 // p_row
    return dict(BLOCK_M=cfg.block_m, BLOCK_N=cfg.block_n, CD=cfg.chunk, NC=nc, STAGES=cfg.stages,
                STATIC_SLOTS=(2 * nc) % cfg.stages == 0, WM=cfg.wm, WN=cfg.wn, NW=cfg.wm * cfg.wn,
                TPR=32 // tpc, TPC=tpc, KW_QK=8, KW_PV=2, P_PP=p_pp, P_MP=8 // p_pp, num_warps=cfg.wm * cfg.wn)


if gluon is not None:
    @gluon.jit
    def _g4_tsk_rows(bt_row, n0, n_hi, stride_kb, stride_ks,
                     ROWS: gl.constexpr, BLOCK_SIZE: gl.constexpr, lay: gl.constexpr):
        offs_n = n0 + gl.arange(0, ROWS, layout=lay)
        ok = offs_n < n_hi
        page = gl.load(bt_row + offs_n // BLOCK_SIZE, mask=ok, other=0).to(gl.int64)
        row = page * stride_kb + (offs_n % BLOCK_SIZE).to(gl.int64) * stride_ks
        return row, ok

    @gluon.jit
    def _g4_tsk_issue(dst, k_base, v_base, rows, ok, C2: gl.constexpr, NC: gl.constexpr, CD: gl.constexpr,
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
    def _g4_tsk_step_issue(ring, g0, k_base, v_base, r_cur, ok_cur, r_nxt, ok_nxt, C2: gl.constexpr,
                           NC: gl.constexpr, CD: gl.constexpr, STAGES: gl.constexpr, STATIC_SLOTS: gl.constexpr,
                           blk: gl.constexpr):
        if STATIC_SLOTS:
            dst = ring.index(C2 % STAGES)
        else:
            dst = ring.index((g0 + C2) % STAGES)
        if C2 < 2 * NC:
            _g4_tsk_issue(dst, k_base, v_base, r_cur, ok_cur, C2, NC, CD, blk)
        else:
            _g4_tsk_issue(dst, k_base, v_base, r_nxt, ok_nxt, C2 - 2 * NC, NC, CD, blk)

    @gluon.jit
    def _g4_tsk_pick(c: gl.constexpr, a0, a1, a2, a3, a4, a5, a6, a7):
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
    def _g4_tsk_reqvec(CU, SEQ, num_reqs, idx, WINDOW: gl.constexpr, G: gl.constexpr, KVH: gl.constexpr,
                       BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr):
        """Per-request (units, segments, tiles, q0, T, seq, lo) vectors at indices idx (masked past num_reqs)."""
        valid = idx < num_reqs
        c0 = gl.load(CU + idx, mask=valid, other=0)
        c1 = gl.load(CU + idx + 1, mask=valid, other=0)
        T = c1 - c0
        seq = gl.load(SEQ + idx, mask=valid, other=0)
        ctx = gl.maximum(seq - T, 0)
        if WINDOW > 0:
            lo = gl.maximum(ctx - WINDOW + 1, 0)
        else:
            lo = ctx * 0
        span = gl.maximum(seq - lo, 0)
        tiles = gl.where(T > 0, (span + BLOCK_N - 1) // BLOCK_N, 0)
        nmb = (T * G + BLOCK_M - 1) // BLOCK_M
        nseg = gl.where(tiles > 0, KVH * nmb, 0)
        return nseg * tiles, nseg, tiles, c0, T, seq, lo

    @gluon.jit
    def _g4_tsk_at(vec, idx, r):
        return gl.sum(gl.where(idx == r, vec, 0), axis=0)

    @gluon.jit
    def _g4_tsk_fwd(
        Q, KC, VC, Out, BT, SEQ, CU, PartAcc, PartM, PartL,
        qk_scale, num_reqs,
        stride_qt, stride_qh, stride_kb, stride_ks, stride_kh, stride_ot, stride_oh, stride_bt,
        KVH: gl.constexpr, G: gl.constexpr, HEAD_DIM: gl.constexpr, WINDOW: gl.constexpr,
        BLOCK_SIZE: gl.constexpr, RP: gl.constexpr,
        BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, CD: gl.constexpr, NC: gl.constexpr,
        STAGES: gl.constexpr, STATIC_SLOTS: gl.constexpr, WM: gl.constexpr, WN: gl.constexpr, NW: gl.constexpr,
        TPR: gl.constexpr, TPC: gl.constexpr, KW_QK: gl.constexpr, KW_PV: gl.constexpr,
        P_PP: gl.constexpr, P_MP: gl.constexpr,
    ):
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
        sq: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 1], threads_per_warp=[4, 8],
                                            warps_per_cta=[NW, 1], order=[1, 0])
        ri_l: gl.constexpr = gl.SliceLayout(1, sq)
        ji_l: gl.constexpr = gl.SliceLayout(0, sq)

        p = gl.program_id(0)
        P = gl.num_programs(0)
        # ---- per-request prefix sums of work units and segments (O(RP^2) broadcast, RP <= 128)
        idx = gl.arange(0, RP, layout=ri_l)
        jdx = gl.arange(0, RP, layout=ji_l)
        units, nseg, tiles, c0v, Tv, seqv, lov = _g4_tsk_reqvec(CU, SEQ, num_reqs, idx, WINDOW, G, KVH,
                                                                BLOCK_M, BLOCK_N)
        units_j, nseg_j, _t, _c, _T, _s, _l = _g4_tsk_reqvec(CU, SEQ, num_reqs, jdx, WINDOW, G, KVH,
                                                             BLOCK_M, BLOCK_N)
        before = gl.expand_dims(jdx, 0) < gl.expand_dims(idx, 1)
        uexcl = gl.sum(gl.where(before, gl.expand_dims(units_j, 0), 0), axis=1)
        sexcl = gl.sum(gl.where(before, gl.expand_dims(nseg_j, 0), 0), axis=1)
        uincl = uexcl + units
        sincl = sexcl + nseg
        U = gl.sum(units, axis=0)
        if U == 0:
            return
        u0 = (p * U) // P
        u1 = ((p + 1) * U) // P
        if u0 >= u1:
            return
        # segment of unit u: request = #(uincl <= u), then (u - uexcl) // tiles within it
        ra = gl.sum((uincl <= u0).to(gl.int32), axis=0)
        s_first = _g4_tsk_at(sexcl, idx, ra) + (u0 - _g4_tsk_at(uexcl, idx, ra)) // _g4_tsk_at(tiles, idx, ra)
        rb = gl.sum((uincl <= u1 - 1).to(gl.int32), axis=0)
        s_last = _g4_tsk_at(sexcl, idx, rb) + (u1 - 1 - _g4_tsk_at(uexcl, idx, rb)) // _g4_tsk_at(tiles, idx, rb)

        q_smem = gl.allocate_shared_memory(Q.dtype.element_ty, [BLOCK_M, HEAD_DIM], smem_l)
        ring = gl.allocate_shared_memory(KC.dtype.element_ty, [STAGES, BLOCK_N, CD], smem_l)
        if WN > 1:
            p_l: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=P_PP, max_phase=P_MP, order=[1, 0])
            p_smem = gl.allocate_shared_memory(VC.dtype.element_ty, [BLOCK_M, BLOCK_N], p_l)
        offs_qd = gl.arange(0, CD, layout=gl.SliceLayout(0, blk))

        for s in range(s_first, s_last + 1):
            r = gl.sum((sincl <= s).to(gl.int32), axis=0)
            q0 = _g4_tsk_at(c0v, idx, r)
            T = _g4_tsk_at(Tv, idx, r)
            seq_len = _g4_tsk_at(seqv, idx, r)
            lo = _g4_tsk_at(lov, idx, r)
            tl_r = _g4_tsk_at(tiles, idx, r)
            sl_ = s - _g4_tsk_at(sexcl, idx, r)
            nmb = (T * G + BLOCK_M - 1) // BLOCK_M
            kvh = sl_ // nmb
            mb = sl_ % nmb
            start = _g4_tsk_at(uexcl, idx, r) + sl_ * tl_r
            ta = gl.maximum(u0, start) - start
            tb = gl.minimum(u1, start + tl_r) - start
            ctx = gl.maximum(seq_len - T, 0)
            rows = T * G
            offs_m = mb * BLOCK_M + gl.arange(0, BLOCK_M, layout=row_l)
            row_ok = offs_m < rows
            node = gl.minimum(offs_m // G, T - 1)
            qpos = ctx + node
            dmax = gl.max(node, axis=0)
            k_lo = lo + ta * BLOCK_N
            k_hi = gl.minimum(lo + tb * BLOCK_N, seq_len)
            n_tiles = tb - ta

            gl.barrier()   # previous segment's readers of q_smem / ring are done
            offs_qr = mb * BLOCK_M + gl.arange(0, BLOCK_M, layout=nrow_l)
            q_row = (q0 + offs_qr // G) * stride_qt + (kvh * G + offs_qr % G) * stride_qh
            q_msk = gl.expand_dims(offs_qr < rows, 1) & gl.expand_dims(offs_qd < CD, 0)
            for i in gl.static_range(NC):
                cp.async_load(q_smem.slice(i * CD, CD, dim=1),
                              Q + gl.expand_dims(q_row, 1) + gl.expand_dims(i * CD + offs_qd, 0), mask=q_msk)
            cp.commit_group()

            bt_row = BT + r.to(gl.int64) * stride_bt
            k_base = KC + kvh * stride_kh
            v_base = VC + kvh * stride_kh
            r_cur, ok_cur = _g4_tsk_rows(bt_row, k_lo, k_hi, stride_kb, stride_ks, BLOCK_N, BLOCK_SIZE, nrow_l)
            for c in gl.static_range(L):
                _g4_tsk_issue(ring.index(c), k_base, v_base, r_cur, ok_cur, c, NC, CD, blk)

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

            for t in range(0, n_tiles):
                g0 = t * (2 * NC)
                n0 = k_lo + t * BLOCK_N
                r_nxt, ok_nxt = _g4_tsk_rows(bt_row, n0 + BLOCK_N, k_hi, stride_kb, stride_ks, BLOCK_N,
                                             BLOCK_SIZE, nrow_l)
                sc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mma)
                for c in gl.static_range(NC):
                    cp.wait_group(L - 1)
                    gl.barrier()
                    _g4_tsk_step_issue(ring, g0, k_base, v_base, r_cur, ok_cur, r_nxt, ok_nxt, c + L, NC, CD,
                                       STAGES, STATIC_SLOTS, blk)
                    qa = q_smem.slice(c * CD, CD, dim=1).load(dot_a_qk)
                    if STATIC_SLOTS:
                        k_sl = ring.index(c % STAGES)
                    else:
                        k_sl = ring.index((g0 + c) % STAGES)
                    kb = k_sl.permute((1, 0)).load(dot_b_qk)
                    sc = mma_v2(qa, kb, sc)
                # masks only where needed: keys past ctx (causal / sequence end) or the window edge
                need = n0 + BLOCK_N > ctx
                if WINDOW > 0:
                    need = need | (ctx + dmax - n0 >= WINDOW)
                if need:
                    offs_n = n0 + gl.arange(0, BLOCK_N, layout=col_l)
                    vis = (gl.expand_dims(offs_n, 0) <= gl.expand_dims(qpos, 1)) & gl.expand_dims(offs_n < k_hi, 0)
                    if WINDOW > 0:
                        vis = vis & ((gl.expand_dims(qpos, 1) - gl.expand_dims(offs_n, 0)) < WINDOW)
                    sc = gl.where(vis, sc, float("-inf"))
                m_new = gl.maximum(m_i, gl.max(sc, axis=1) * qk_scale)
                m_use = gl.where(m_new == float("-inf"), 0.0, m_new)
                alpha_r = gl.exp2(m_i - m_use)
                alpha = gl.expand_dims(alpha_r, 1)
                pr = gl.exp2(sc * qk_scale - gl.expand_dims(m_use, 1))
                l_i = l_i * alpha_r + gl.sum(pr, axis=1)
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
                    p_smem.store(pr.to(VC.dtype.element_ty))
                    gl.barrier()
                    pa = p_smem.load(dot_a_pv)
                else:
                    pa = gl.convert_layout(pr.to(VC.dtype.element_ty), dot_a_pv)
                for c in gl.static_range(NC):
                    cp.wait_group(L - 1)
                    gl.barrier()
                    _g4_tsk_step_issue(ring, g0, k_base, v_base, r_cur, ok_cur, r_nxt, ok_nxt, NC + c + L, NC, CD,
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

            rmask = gl.expand_dims(row_ok, 1)
            if (ta == 0) & (tb == tl_r):
                head = kvh * G + offs_m % G
                o_rows = Out + gl.expand_dims((q0 + node) * stride_ot + head * stride_oh, 1)
                inv = gl.expand_dims(1.0 / gl.where(l_i > 0.0, l_i, 1.0), 1)
                for c in gl.static_range(NC):
                    offs_d = c * CD + gl.arange(0, CD, layout=col_l)
                    o = _g4_tsk_pick(c, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7)
                    gl.store(o_rows + gl.expand_dims(offs_d, 0), (o * inv).to(Out.dtype.element_ty),
                             mask=rmask & gl.expand_dims(offs_d < HEAD_DIM, 0))
            else:
                slot = (s != s_first).to(gl.int32)
                base = (p * 2 + slot).to(gl.int64)
                pa_rows = PartAcc + base * (BLOCK_M * HEAD_DIM) + gl.expand_dims(
                    (offs_m - mb * BLOCK_M).to(gl.int64) * HEAD_DIM, 1)
                for c in gl.static_range(NC):
                    offs_d = c * CD + gl.arange(0, CD, layout=col_l)
                    o = _g4_tsk_pick(c, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7)
                    gl.store(pa_rows + gl.expand_dims(offs_d, 0), o,
                             mask=rmask & gl.expand_dims(offs_d < HEAD_DIM, 0))
                gl.store(PartM + base * BLOCK_M + (offs_m - mb * BLOCK_M), m_i, mask=row_ok)
                gl.store(PartL + base * BLOCK_M + (offs_m - mb * BLOCK_M), l_i, mask=row_ok)


if triton is not None:
    @triton.jit
    def _g4_tsk_merge(Out, CU, SEQ, PartAcc, PartM, PartL, num_reqs, P, stride_ot, stride_oh,
                      KVH: tl.constexpr, G: tl.constexpr, HEAD_DIM: tl.constexpr, WINDOW: tl.constexpr,
                      RP: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, CD: tl.constexpr):
        """One program per (segment, CD-column chunk): combine the partials of a segment cut by program ranges."""
        s = tl.program_id(0)
        cch = tl.program_id(1)
        idx = tl.arange(0, RP)
        valid = idx < num_reqs
        c0 = tl.load(CU + idx, mask=valid, other=0)
        c1 = tl.load(CU + idx + 1, mask=valid, other=0)
        T = c1 - c0
        seq = tl.load(SEQ + idx, mask=valid, other=0)
        ctx = tl.maximum(seq - T, 0)
        if WINDOW > 0:
            lo = tl.maximum(ctx - WINDOW + 1, 0)
        else:
            lo = ctx * 0
        span = tl.maximum(seq - lo, 0)
        tiles = tl.where(T > 0, (span + BLOCK_N - 1) // BLOCK_N, 0)
        nmb = (T * G + BLOCK_M - 1) // BLOCK_M
        nseg = tl.where(tiles > 0, KVH * nmb, 0)
        units = nseg * tiles
        uexcl = tl.cumsum(units, axis=0) - units
        sincl = tl.cumsum(nseg, axis=0)
        sexcl = sincl - nseg
        U = tl.sum(units, axis=0)
        if s >= tl.sum(nseg, axis=0):
            return
        r = tl.sum((sincl <= s).to(tl.int32), axis=0)
        sel = idx == r
        q0 = tl.sum(tl.where(sel, c0, 0), axis=0)
        Tr = tl.sum(tl.where(sel, T, 0), axis=0)
        tl_r = tl.sum(tl.where(sel, tiles, 0), axis=0)
        sl_ = s - tl.sum(tl.where(sel, sexcl, 0), axis=0)
        nm = (Tr * G + BLOCK_M - 1) // BLOCK_M
        kvh = sl_ // nm
        mb = sl_ % nm
        start = tl.sum(tl.where(sel, uexcl, 0), axis=0) + sl_ * tl_r
        end = start + tl_r
        p_first = ((start + 1) * P - 1) // U
        p_last = (end * P - 1) // U
        if p_first == p_last:
            return
        offs_m = tl.arange(0, BLOCK_M)
        offs_d = cch * CD + tl.arange(0, CD)
        row_ok = mb * BLOCK_M + offs_m < Tr * G
        m_max = tl.full([BLOCK_M], float("-inf"), tl.float32)
        for pp in range(p_first, p_last + 1):
            slot = tl.where((pp > p_first) | ((pp * U) // P == start), 0, 1)
            base = (pp * 2 + slot).to(tl.int64)
            m_max = tl.maximum(m_max, tl.load(PartM + base * BLOCK_M + offs_m, mask=row_ok, other=float("-inf")))
        m_ref = tl.where(m_max == float("-inf"), 0.0, m_max)
        l_tot = tl.zeros([BLOCK_M], dtype=tl.float32)
        o = tl.zeros([BLOCK_M, CD], dtype=tl.float32)
        for pp in range(p_first, p_last + 1):
            slot = tl.where((pp > p_first) | ((pp * U) // P == start), 0, 1)
            base = (pp * 2 + slot).to(tl.int64)
            w = tl.exp2(tl.load(PartM + base * BLOCK_M + offs_m, mask=row_ok, other=float("-inf")) - m_ref)
            l_tot += tl.load(PartL + base * BLOCK_M + offs_m, mask=row_ok, other=0.0) * w
            a = tl.load(PartAcc + base * (BLOCK_M * HEAD_DIM) + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
                        mask=row_ok[:, None], other=0.0)
            o += a * w[:, None]
        inv = 1.0 / tl.where(l_tot > 0.0, l_tot, 1.0)
        grow = mb * BLOCK_M + offs_m
        node = grow // G
        head = kvh * G + grow % G
        ptr = Out + (q0 + node)[:, None] * stride_ot + head[:, None] * stride_oh + offs_d[None, :]
        tl.store(ptr, (o * inv[:, None]).to(Out.dtype.element_ty), mask=row_ok[:, None])


class Workspace:
    """Partial buffers: P programs x 2 slots x BLOCK_M rows (acc fp32 x D, m, l)."""

    def __init__(self, num_reqs, num_kv_heads, max_q, group, head_dim, cfg: TskConfig, device):
        P = cfg.progs
        self.acc = torch.empty((P, 2, cfg.block_m, head_dim), dtype=torch.float32, device=device)
        self.m = torch.empty((P, 2, cfg.block_m), dtype=torch.float32, device=device)
        self.l = torch.empty((P, 2, cfg.block_m), dtype=torch.float32, device=device)
        self.max_segs = num_reqs * num_kv_heads * cdiv(max_q * group, cfg.block_m)


def target_attention(q, key_cache, value_cache, out, block_table, seq_lens, cu_q, max_q, window, scale,
                     cfg: TskConfig, ws: Workspace):
    """Chain-verify attention (causal, window by position), out [rows, H, D] written in place."""
    if gluon is None:
        raise RuntimeError(f"gluon unavailable: {GLUON_ERROR}")
    rows_total, H, D = q.shape
    R = block_table.shape[0]
    bs, KVH = key_cache.shape[1], key_cache.shape[2]
    assert value_cache.stride()[:3] == key_cache.stride()[:3] and key_cache.stride(3) == 1
    assert q.stride(2) == 1 and out.stride(2) == 1
    G = H // KVH
    err = fit_error(cfg, D)
    assert err is None, f"{cfg}: {err}"
    RP = max(16, triton.next_power_of_2(R))
    assert RP <= 128, "stream-K prefix needs <= 128 requests"
    P = cfg.progs
    _g4_tsk_fwd[(P,)](
        q, key_cache, value_cache, out, block_table, seq_lens, cu_q, ws.acc, ws.m, ws.l,
        float(scale) * LOG2E, int(R),
        q.stride(0), q.stride(1), key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        out.stride(0), out.stride(1), block_table.stride(0),
        KVH=KVH, G=G, HEAD_DIM=D, WINDOW=int(window), BLOCK_SIZE=int(bs), RP=RP, **launch_meta(cfg, D),
    )
    _g4_tsk_merge[(ws.max_segs, D // cfg.chunk)](
        out, cu_q, seq_lens, ws.acc, ws.m, ws.l, int(R), int(P), out.stride(0), out.stride(1),
        KVH=KVH, G=G, HEAD_DIM=D, WINDOW=int(window), RP=RP, BLOCK_M=cfg.block_m, BLOCK_N=cfg.block_n,
        CD=cfg.chunk, num_warps=4,
    )
    return out


def bench_configs(kind, R, max_q, head_dim, kvh, group, sms, names=()):
    """Candidate configs for kernels/target_attn_bench.py (names: str(cfg) filter)."""
    out = []
    for t in TILES["full" if kind == "global" else "sliding"]:
        for pps in (1, 2):
            cfg = TskConfig(*t, progs_per_sm=pps, sms=sms)
            if fit_error(cfg, head_dim):
                continue
            if pps == 2 and smem_bytes(cfg, head_dim) * 2 > 100 * 1024:
                continue   # two programs per SM only when both fit in the SM's shared memory
            if names and str(cfg) not in names:
                continue
            out.append(cfg)
    return out
