"""Patch runtime (no image edit of its own): split-K decode attention for the Gemma 4 MTP draft over the FP8 e4m3 KV
shadow of ``draft_kv_fp8`` (Triton, sm_120), "dfa". Loaded by path from ``draft_kv_fp8.setup`` when G4_DRAFT_ATTN_FP8 is
set; ``kernels/draft_attn_fp8.py`` (lab shim) and its bench import THIS file, so there is one copy of the kernels.
Bench: kernels/draft_attn_fp8_bench.py (results/kernels/*draft_attn_fp8_bench*).

Problem (src/g4bench/patches/draft_kv_fp8.py): the draft's 4 layers (sliding x3, full) read an FP8 e4m3 copy
(per-tensor scale) of the target's last sliding layer (8 KV heads, head_dim 256, window 1024, block size 16) and
last full layer (1 KV head, head_dim 512, block size 64), with 16 query heads (G = 2 resp. 16 per KV head) and
q_len 1..8 per request. Cache views exactly as vLLM's Triton backend hands them to ``unified_attention``:
``k, v = kv.transpose(1, 2).split(head_dim, -1)`` of a ``[num_blocks, KVH, block_size, 2 * head_dim]`` tensor, i.e.
``[num_blocks, block_size, KVH, head_dim]`` with arbitrary block / slot / head strides and the last dim contiguous;
token j of request r at ``block_table[r, j // block_size]``, slot ``j % block_size``. seq_lens include the query
tokens (context = seq_len - q_len); query token i sees keys j <= context + i and, with a window W, context + i - j < W
(= vLLM ``window_size=(W - 1, 0)``).

Why: vLLM's 2D kernel launches one program per (request, KV head) = 128 programs at 16 requests that each walk the
whole 1024-token window: latency bound at ~1.07 TB/s (59.5 us per sliding call), so the L2-resident second and third
sliding calls of a draft pass cannot go faster either. Its 3D kernel splits the context but re-reads Q / writes
segment partials with BLOCK_Q padding and needs a separate reduce launch.

This kernel: program = (split, row block, request * KV head), 1-D grid (optionally walked in reverse, ``reverse``:
bitwise-identical outputs, the previous call's most recently read KV comes first). The key range of a row block
([window start of its first query token, causal end of its last]) is cut on the device into ``num_splits`` ranges of
whole BLOCK_N tiles (CUDA-graph safe for any seq_lens). S == 1 writes the normalised output directly; S > 1 writes
unnormalised fp32 (acc, m, l) partials and the last program of a (request, KV head, row block) to arrive merges them
(acq_rel counter, reset by the merger: one launch, graph-replay safe; pattern of kernels/tree_verify_attn.py).
Two compute paths, both fp32-accumulated, BF16 (any float) output:
  * ``pair``  (G = 2, q_len 1: the sliding draft call): no tensor cores. Each of the BLOCK_N key lanes of a tile keeps
    its own online-softmax state (m, l per lane, acc [BLOCK_N, D] per q head) so the loop has NO cross-thread
    reduction or barrier; lanes are combined once at the end. K / V fp8 -> fp32 in registers, next tile's raw FP8
    loads issued before the current tile's math (register double buffer, 8 regs per tile).
  * ``dot``   (any G, q_len <= 8; the full layer): packed (query token, head) rows, row = qi * G + g, BLOCK_M rows per
    program, Q fp16 (exact for BF16 values in fp16 range), K / V fp8 -> fp16 (exact), mma via tl.dot, P in fp16,
    software pipelined by Triton (num_stages).
K / V per-tensor scales are folded into the QK scale and the final normalisation.
"""

from __future__ import annotations

from typing import NamedTuple

try:
    import torch
except Exception:  # noqa: BLE001
    torch = None

import triton
import triton.language as tl

LOG2E = 1.4426950408889634
MAX_SPLITS = 32  # reduce-kernel merges (one compiled variant for every split count)


class DfaConfig(NamedTuple):
    path: str        # "pair" | "dot"
    block_n: int
    warps: int
    stages: int
    splits: int
    block_m: int = 16  # dot path only
    merge: str = "last"  # S > 1: "last" (last-arriving program merges) | "kernel" (separate parallel reduce launch)
    prefetch: int = 1    # pair path: tiles of raw FP8 loads in flight ahead of the math (1 | 2)

    @property
    def name(self) -> str:
        rk = "_rk" if (self.merge == "kernel" and self.splits > 1) else ""
        if self.path == "pair":
            return f"pair_n{self.block_n}_w{self.warps}_pf{self.prefetch}_s{self.splits}{rk}"
        return f"dot_m{self.block_m}_n{self.block_n}_w{self.warps}_st{self.stages}_s{self.splits}{rk}"


# ------------------------------------------------------------------------------------------------------ kernels
@triton.jit
def _dfa_merge(PartAcc, PartM, PartL, Out, out_rows, offs_m, offs_d, row_ok, pbase, num_splits, v_scale,
               BLOCK_M: tl.constexpr, D: tl.constexpr):
    """Last-arriving program: log-sum-exp merge of num_splits partials [S, BLOCK_M, D] starting at row pbase."""
    m_max = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    for sp in range(0, num_splits):
        m_max = tl.maximum(m_max, tl.load(PartM + (pbase + sp) * BLOCK_M + offs_m, mask=row_ok, other=float("-inf")))
    m_ref = tl.where(m_max == float("-inf"), 0.0, m_max)
    l_tot = tl.zeros([BLOCK_M], dtype=tl.float32)
    o = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    for sp in range(0, num_splits):
        m_s = tl.load(PartM + (pbase + sp) * BLOCK_M + offs_m, mask=row_ok, other=float("-inf"))
        l_s = tl.load(PartL + (pbase + sp) * BLOCK_M + offs_m, mask=row_ok, other=0.0)
        w = tl.exp2(m_s - m_ref)
        l_tot += l_s * w
        pa = PartAcc + ((pbase + sp) * BLOCK_M + offs_m).to(tl.int64)[:, None] * D + offs_d[None, :]
        o += tl.load(pa, mask=(row_ok & (l_s > 0.0))[:, None], other=0.0) * w[:, None]
    o = o * (v_scale / tl.where(l_tot > 0.0, l_tot, 1.0))[:, None]
    tl.store(out_rows[:, None] + offs_d[None, :], o.to(Out.dtype.element_ty), mask=row_ok[:, None])


@triton.jit(do_not_specialize=["CuQ", "num_splits", "stride_ot", "stride_oh", "N_MB"])
def _dfa_reduce(PartAcc, PartM, PartL, Out, CuQ, num_splits, v_scale, stride_ot, stride_oh, N_MB,
                KVH: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, SP: tl.constexpr):
    """MODE 2: one program per (group, partial row): merges the num_splits (<= SP) partials of that row."""
    grp = tl.program_id(0)
    r = tl.program_id(1)
    bh = grp // N_MB
    mb = grp % N_MB
    req = bh // KVH
    kvh = bh % KVH
    q_start = tl.load(CuQ + req)
    ql = tl.load(CuQ + req + 1) - q_start
    row = mb * BLOCK_M + r
    qi = row // G
    g = row % G
    if qi < ql:
        sp = tl.arange(0, SP)
        sp_ok = sp < num_splits
        prow = (grp * num_splits + sp) * BLOCK_M + r
        m = tl.load(PartM + prow, mask=sp_ok, other=float("-inf"))
        l = tl.load(PartL + prow, mask=sp_ok, other=0.0)
        mx = tl.max(m, axis=0)
        mx = tl.where(mx == float("-inf"), 0.0, mx)
        w = tl.exp2(m - mx)
        lt = tl.sum(l * w, axis=0)
        offs_d = tl.arange(0, D)
        a = tl.load(PartAcc + prow.to(tl.int64)[:, None] * D + offs_d[None, :], mask=(sp_ok & (l > 0.0))[:, None],
                    other=0.0)
        o = tl.sum(a * w[:, None], axis=0) * (v_scale / tl.where(lt > 0.0, lt, 1.0))
        tl.store(Out + (q_start + qi).to(tl.int64) * stride_ot + (kvh * G + g) * stride_oh + offs_d,
                 o.to(Out.dtype.element_ty))


@triton.jit
def _dfa_tile(K, V, bt_row, offs_n, end, offs_d, stride_kb, stride_ks, head_off, BS: tl.constexpr):
    n_ok = offs_n < end
    blk = tl.load(bt_row + offs_n // BS, mask=n_ok, other=0).to(tl.int64)
    roff = blk * stride_kb + (offs_n % BS).to(tl.int64) * stride_ks + head_off
    k = tl.load(K + roff[:, None] + offs_d[None, :], mask=n_ok[:, None], other=0.0)
    v = tl.load(V + roff[:, None] + offs_d[None, :], mask=n_ok[:, None], other=0.0)
    return k, v, n_ok


_NOSPEC = ["BT", "SeqLens", "CuQ", "num_splits", "stride_qt", "stride_qh", "stride_ot", "stride_oh", "stride_bt"]


@triton.jit(do_not_specialize=_NOSPEC + ["N_MB"])
def _dfa_dot_fwd(Q, K, V, Out, BT, SeqLens, CuQ, PartAcc, PartM, PartL, Counter,
                 qk_scale, v_scale, num_splits,
                 stride_qt, stride_qh, stride_kb, stride_ks, stride_kh, stride_ot, stride_oh, stride_bt, N_MB,
                 KVH: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr,
                 BLOCK_N: tl.constexpr, BS: tl.constexpr, WINDOW: tl.constexpr, REVERSE: tl.constexpr,
                 MODE: tl.constexpr):
    pid = tl.program_id(0)
    if REVERSE:
        pid = tl.num_programs(0) - 1 - pid
    split = pid % num_splits
    rest = pid // num_splits
    mb = rest % N_MB
    bh = rest // N_MB
    req = bh // KVH
    kvh = bh % KVH
    q_start = tl.load(CuQ + req)
    ql = tl.load(CuQ + req + 1) - q_start
    seq = tl.load(SeqLens + req)
    ctx = seq - ql
    offs_m = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    qi = offs_m // G
    g = offs_m % G
    row_ok = qi < ql
    qi_lo = (mb * BLOCK_M) // G
    qi_hi = tl.minimum(ql - 1, ((mb + 1) * BLOCK_M - 1) // G)
    hi = ctx + qi_hi + 1
    if WINDOW > 0:
        lo = tl.maximum(ctx + qi_lo - (WINDOW - 1), 0)
    else:
        lo = 0
    span = tl.where(qi_lo < ql, tl.maximum(hi - lo, 0), 0)  # row block past this request's queries: no keys
    chunk = tl.cdiv(tl.cdiv(span, num_splits), BLOCK_N) * BLOCK_N
    start = lo + split * chunk
    end = tl.minimum(start + chunk, lo + span)

    offs_d = tl.arange(0, D)
    tok = q_start + tl.where(row_ok, qi, 0)
    head = kvh * G + g
    q = tl.load(Q + tok.to(tl.int64)[:, None] * stride_qt + head[:, None] * stride_qh + offs_d[None, :],
                mask=row_ok[:, None], other=0.0).to(tl.float16)
    qpos = ctx + qi
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    bt_row = BT + req.to(tl.int64) * stride_bt
    head_off = kvh.to(tl.int64) * stride_kh
    for n0 in range(start, end, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        n_ok = offs_n < end
        blk = tl.load(bt_row + offs_n // BS, mask=n_ok, other=0).to(tl.int64)
        roff = blk * stride_kb + (offs_n % BS).to(tl.int64) * stride_ks + head_off
        k = tl.load(K + roff[:, None] + offs_d[None, :], mask=n_ok[:, None], other=0.0)
        v = tl.load(V + roff[:, None] + offs_d[None, :], mask=n_ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k.to(tl.float16))) * qk_scale
        ok = n_ok[None, :] & (offs_n[None, :] <= qpos[:, None])
        if WINDOW > 0:
            ok = ok & (qpos[:, None] - offs_n[None, :] < WINDOW)
        s = tl.where(ok, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
        m_i = m_new

    out_rows = Out + tok.to(tl.int64) * stride_ot + head * stride_oh
    if MODE == 0:
        o = acc * (v_scale / tl.where(l_i > 0.0, l_i, 1.0))[:, None]
        tl.store(out_rows[:, None] + offs_d[None, :], o.to(Out.dtype.element_ty), mask=row_ok[:, None])
    else:
        grp = bh * N_MB + mb
        prow = (grp * num_splits + split) * BLOCK_M + offs_m - mb * BLOCK_M
        tl.store(PartAcc + prow.to(tl.int64)[:, None] * D + offs_d[None, :], acc,
                 mask=(row_ok & (l_i > 0.0))[:, None])
        tl.store(PartM + prow, m_i, mask=row_ok)
        tl.store(PartL + prow, l_i, mask=row_ok)
        if MODE == 1:
            tl.debug_barrier()
            prev = tl.atomic_add(Counter + grp, 1, sem="acq_rel")
            if prev == num_splits - 1:
                _dfa_merge(PartAcc, PartM, PartL, Out, out_rows, offs_m - mb * BLOCK_M, offs_d, row_ok,
                           grp * num_splits, num_splits, v_scale, BLOCK_M, D)
                tl.atomic_xchg(Counter + grp, 0)


@triton.jit(do_not_specialize=_NOSPEC)
def _dfa_pair_fwd(Q, K, V, Out, BT, SeqLens, CuQ, PartAcc, PartM, PartL, Counter,
                  qk_scale, v_scale, num_splits,
                  stride_qt, stride_qh, stride_kb, stride_ks, stride_kh, stride_ot, stride_oh, stride_bt,
                  KVH: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr, BS: tl.constexpr,
                  WINDOW: tl.constexpr, REVERSE: tl.constexpr, MODE: tl.constexpr, PF: tl.constexpr):
    """G = 2, q_len 1 (one query token, 2 q heads per KV head). Partial rows: 2 per (request, KV head, split)."""
    pid = tl.program_id(0)
    if REVERSE:
        pid = tl.num_programs(0) - 1 - pid
    split = pid % num_splits
    bh = pid // num_splits
    req = bh // KVH
    kvh = bh % KVH
    q_start = tl.load(CuQ + req)
    has_q = (tl.load(CuQ + req + 1) - q_start) > 0  # padded (CUDA-graph) requests carry no query token
    tok = q_start.to(tl.int64)
    seq = tl.load(SeqLens + req)
    hi = seq  # = ctx + 1
    if WINDOW > 0:
        lo = tl.maximum(seq - WINDOW, 0)
    else:
        lo = 0
    span = tl.where(has_q, tl.maximum(hi - lo, 0), 0)
    chunk = tl.cdiv(tl.cdiv(span, num_splits), BLOCK_N) * BLOCK_N
    start = lo + split * chunk
    end = tl.minimum(start + chunk, hi)

    offs_d = tl.arange(0, D)
    offs_t = tl.arange(0, BLOCK_N)
    q_base = Q + tok * stride_qt + (kvh * 2) * stride_qh
    q0 = tl.load(q_base + offs_d).to(tl.float32) * qk_scale
    q1 = tl.load(q_base + stride_qh + offs_d).to(tl.float32) * qk_scale
    m0 = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
    m1 = tl.full([BLOCK_N], float("-inf"), dtype=tl.float32)
    l0 = tl.zeros([BLOCK_N], dtype=tl.float32)
    l1 = tl.zeros([BLOCK_N], dtype=tl.float32)
    a0 = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    a1 = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    bt_row = BT + req.to(tl.int64) * stride_bt
    head_off = kvh.to(tl.int64) * stride_kh
    # prologue: the first PF tiles' raw FP8 loads (register ring)
    k_a, v_a, ok_a = _dfa_tile(K, V, bt_row, start + offs_t, end, offs_d, stride_kb, stride_ks, head_off, BS)
    if PF == 2:
        k_b, v_b, ok_b = _dfa_tile(K, V, bt_row, start + BLOCK_N + offs_t, end, offs_d, stride_kb, stride_ks,
                                   head_off, BS)
    else:
        k_b, v_b, ok_b = k_a, v_a, ok_a
    for n0 in range(start, end, BLOCK_N):
        cur_ok = ok_a
        k = k_a.to(tl.float32)
        v = v_a.to(tl.float32)
        # issue the loads PF tiles ahead before this tile's math
        if PF == 2:
            k_a, v_a, ok_a = k_b, v_b, ok_b
            k_b, v_b, ok_b = _dfa_tile(K, V, bt_row, n0 + 2 * BLOCK_N + offs_t, end, offs_d, stride_kb, stride_ks,
                                       head_off, BS)
        else:
            k_a, v_a, ok_a = _dfa_tile(K, V, bt_row, n0 + BLOCK_N + offs_t, end, offs_d, stride_kb, stride_ks,
                                       head_off, BS)

        s0 = tl.where(cur_ok, tl.sum(k * q0[None, :], axis=1), float("-inf"))
        s1 = tl.where(cur_ok, tl.sum(k * q1[None, :], axis=1), float("-inf"))
        n0m = tl.maximum(m0, s0)
        n1m = tl.maximum(m1, s1)
        z0 = tl.where(n0m == float("-inf"), 0.0, n0m)
        z1 = tl.where(n1m == float("-inf"), 0.0, n1m)
        al0 = tl.exp2(m0 - z0)
        al1 = tl.exp2(m1 - z1)
        p0 = tl.exp2(s0 - z0)
        p1 = tl.exp2(s1 - z1)
        l0 = l0 * al0 + p0
        l1 = l1 * al1 + p1
        a0 = a0 * al0[:, None] + p0[:, None] * v
        a1 = a1 * al1[:, None] + p1[:, None] * v
        m0 = n0m
        m1 = n1m

    # combine the BLOCK_N lanes
    M0r = tl.max(m0, axis=0)  # -inf for an empty split (stored raw: the merge ignores it)
    M1r = tl.max(m1, axis=0)
    M0 = tl.where(M0r == float("-inf"), 0.0, M0r)
    M1 = tl.where(M1r == float("-inf"), 0.0, M1r)
    w0 = tl.exp2(m0 - M0)
    w1 = tl.exp2(m1 - M1)
    L0 = tl.sum(l0 * w0, axis=0)
    L1 = tl.sum(l1 * w1, axis=0)
    o0 = tl.sum(a0 * w0[:, None], axis=0)
    o1 = tl.sum(a1 * w1[:, None], axis=0)
    out0 = Out + tok * stride_ot + (kvh * 2) * stride_oh
    if MODE == 0:
        if has_q:
            tl.store(out0 + offs_d, (o0 * (v_scale / tl.where(L0 > 0.0, L0, 1.0))).to(Out.dtype.element_ty))
            tl.store(out0 + stride_oh + offs_d,
                     (o1 * (v_scale / tl.where(L1 > 0.0, L1, 1.0))).to(Out.dtype.element_ty))
    else:
        prow = (bh * num_splits + split) * 2
        if L0 > 0.0:
            tl.store(PartAcc + prow.to(tl.int64) * D + offs_d, o0)
        if L1 > 0.0:
            tl.store(PartAcc + (prow + 1).to(tl.int64) * D + offs_d, o1)
        tl.store(PartM + prow, M0r)
        tl.store(PartM + prow + 1, M1r)
        tl.store(PartL + prow, L0)
        tl.store(PartL + prow + 1, L1)
        if MODE == 1:
            tl.debug_barrier()
            prev = tl.atomic_add(Counter + bh, 1, sem="acq_rel")
            if prev == num_splits - 1:
                offs_m = tl.arange(0, 2)
                out_rows = out0 + offs_m * stride_oh
                _dfa_merge(PartAcc, PartM, PartL, Out, out_rows, offs_m, offs_d, (offs_m < 2) & has_q,
                           bh * num_splits, num_splits, v_scale, 2, D)
                tl.atomic_xchg(Counter + bh, 0)


# ------------------------------------------------------------------------------------------------------ host side
def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def rows_per_group(cfg: DfaConfig) -> int:
    return 2 if cfg.path == "pair" else cfg.block_m


def n_row_blocks(cfg: DfaConfig, max_q_len: int, group: int) -> int:
    return 1 if cfg.path == "pair" else cdiv(max_q_len * group, cfg.block_m)


def alloc_workspace(num_reqs: int, num_kv_heads: int, max_q_len: int, group: int, head_dim: int, cfg: DfaConfig,
                    device):
    """(part_acc fp32 [groups * S * rows, D], part_m, part_l fp32 [groups * S * rows], counters int32 zeros [groups]);
    None for S == 1. The kernel leaves the counters at zero (graph-replay safe)."""
    if cfg.splits <= 1:
        return None
    grp = num_reqs * num_kv_heads * n_row_blocks(cfg, max_q_len, group)
    rows = grp * cfg.splits * rows_per_group(cfg)
    return (torch.empty((rows, head_dim), dtype=torch.float32, device=device),
            torch.empty(rows, dtype=torch.float32, device=device),
            torch.empty(rows, dtype=torch.float32, device=device),
            torch.zeros(grp, dtype=torch.int32, device=device))


def supports(cfg: DfaConfig, group: int, max_q_len: int, head_dim: int) -> bool:
    if head_dim & (head_dim - 1):
        return False
    if cfg.path == "pair":
        return group == 2 and max_q_len == 1
    return cfg.block_m >= 16 and max_q_len <= 8


def draft_attention_fp8(q, k_cache, v_cache, out, block_table, seq_lens, cu_q, max_q_len: int, window: int,
                        softmax_scale: float, cfg: DfaConfig, workspace=None, k_scale: float = 1.0,
                        v_scale: float = 1.0, reverse: bool = False):
    """q / out [tokens, H, D] (last dim contiguous); k_cache / v_cache [num_blocks, block_size, KVH, D] FP8 views with
    identical block / slot / head strides; block_table [R, max_blocks] int32; seq_lens [R] (incl. query tokens);
    cu_q [R + 1]; window 0 = full attention. ``workspace`` from alloc_workspace (needed when cfg.splits > 1)."""
    T, H, D = q.shape
    R = cu_q.shape[0] - 1  # block_table may be a larger persistent buffer
    bs, KVH = k_cache.shape[1], k_cache.shape[2]
    assert v_cache.shape == k_cache.shape and v_cache.stride() == k_cache.stride() and k_cache.stride(3) == 1
    assert q.stride(2) == 1 and out.stride(2) == 1 and H % KVH == 0
    G = H // KVH
    assert supports(cfg, G, max_q_len, D), f"{cfg.name} cannot run G={G} q_len={max_q_len} D={D}"
    S = max(1, int(cfg.splits))
    assert S <= MAX_SPLITS or cfg.merge != "kernel", f"reduce kernel merges at most {MAX_SPLITS} splits"
    direct = S == 1
    mode = 0 if direct else (2 if cfg.merge == "kernel" else 1)
    if direct:
        pa = pm = pl = cnt = out
    else:
        assert workspace is not None, "split mode needs alloc_workspace(...)"
        pa, pm, pl, cnt = workspace
    qk = float(softmax_scale) * float(k_scale) * LOG2E
    common = (q, k_cache, v_cache, out, block_table, seq_lens, cu_q, pa, pm, pl, cnt, qk, float(v_scale), S,
              q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
              out.stride(0), out.stride(1), block_table.stride(0))
    if cfg.path == "pair":
        _dfa_pair_fwd[(R * KVH * S,)](*common, KVH=KVH, D=D, BLOCK_N=cfg.block_n, BS=int(bs), WINDOW=int(window),
                                      REVERSE=bool(reverse), MODE=mode, PF=int(cfg.prefetch), num_warps=cfg.warps,
                                      num_stages=1)
        nmb, rows, g_ = 1, 2, 2
    else:
        nmb = n_row_blocks(cfg, max_q_len, G)
        _dfa_dot_fwd[(R * KVH * nmb * S,)](*common, nmb, KVH=KVH, G=G, D=D, BLOCK_M=cfg.block_m,
                                           BLOCK_N=cfg.block_n, BS=int(bs), WINDOW=int(window),
                                           REVERSE=bool(reverse), MODE=mode, num_warps=cfg.warps,
                                           num_stages=cfg.stages)
        rows, g_ = cfg.block_m, G
    if mode == 2:
        _dfa_reduce[(R * KVH * nmb, rows)](pa, pm, pl, out, cu_q, S, float(v_scale), out.stride(0), out.stride(1),
                                          nmb, KVH=KVH, G=g_, D=D, BLOCK_M=rows, SP=MAX_SPLITS, num_warps=4)
    return out


def reference_attention(q, k_cache, v_cache, block_table, seq_lens, cu_q, window: int, softmax_scale: float,
                        k_scale: float = 1.0, v_scale: float = 1.0):
    """fp32 reference on the dequantised cache (same masking as above). Returns fp32 [tokens, H, D]."""
    T, H, D = q.shape
    KVH, bs = k_cache.shape[2], k_cache.shape[1]
    G = H // KVH
    out = torch.zeros((T, H, D), dtype=torch.float32, device=q.device)
    for r in range(block_table.shape[0]):
        a, b = int(cu_q[r]), int(cu_q[r + 1])
        ql = b - a
        seq = int(seq_lens[r])
        if ql == 0:
            continue
        ctx = seq - ql
        lo = max(0, ctx - (window - 1)) if window else 0
        j = torch.arange(lo, seq, device=q.device)
        blk = block_table[r, (j // bs)].long()
        # gather as uint8 (advanced indexing is not implemented for every float8 dtype), then dequantise
        kk = k_cache.view(torch.uint8)[blk, j % bs].view(k_cache.dtype).float() * k_scale  # [n, KVH, D]
        vv = v_cache.view(torch.uint8)[blk, j % bs].view(v_cache.dtype).float() * v_scale
        qq = q[a:b].float().view(ql, KVH, G, D)
        s = torch.einsum("ikgd,nkd->ikgn", qq, kk) * softmax_scale
        qpos = ctx + torch.arange(ql, device=q.device)
        ok = j[None, :] <= qpos[:, None]
        if window:
            ok &= (qpos[:, None] - j[None, :]) < window
        s = s.masked_fill(~ok[:, None, None, :], float("-inf"))
        p = torch.softmax(s, dim=-1)
        out[a:b] = torch.einsum("ikgn,nkd->ikgd", p, vv).reshape(ql, H, D)
    return out


# ------------------------------------------------------------------------------------------------------ serving
# Used by draft_kv_fp8 (G4_DRAFT_ATTN_FP8=1): the draft layers' shadow-path calls run draft_attention_fp8 instead of
# vLLM's unified_attention. Configs per (layer kind, num_reqs, max_query_len) from the bench (cold / in-step winners,
# results/kernels/20261126T023204Z-draft_attn_fp8_bench-8f61b3). Every choice is a pure function of shapes that are
# fixed per captured CUDA graph; split ranges come from the device seq_lens.
def pick_config(kind: str, num_reqs: int, max_q: int, sms: int) -> tuple[DfaConfig, bool]:
    """(config, alternate): alternate = odd sliding draft layers walk their programs in reverse (L2 reuse of the
    previous sliding call's tail; bitwise-identical outputs)."""
    R = max(1, int(num_reqs))
    if kind == "sliding":
        if max_q <= 1:
            if R <= 8:
                return DfaConfig("pair", 16, 4, 1, 4, merge="kernel"), False
            if R <= 16:
                return DfaConfig("pair", 32, 8, 1, 1), False
            if R <= 32:
                return DfaConfig("pair", 16, 4, 1, 4, merge="kernel"), True
            return DfaConfig("pair", 32, 8, 1, 1), True
        s = max(1, min(8, (2 * sms) // (R * 8)))
        return DfaConfig("dot", 32, 4, 3, s, merge="kernel"), False
    nmb = max(1, int(max_q))  # G = 16 rows per query token, BLOCK_M 16
    s = max(1, min(MAX_SPLITS, sms // (R * nmb)))
    return DfaConfig("dot", 32, 8 if R >= 64 else 4, 2, s, merge="kernel"), False


def workspace_floats(kind: str, kvh: int, group: int, head_dim: int, max_reqs: int, sms: int, min_reqs: int = 1):
    """(acc floats, m/l floats) covering every (num_reqs <= max_reqs, q_len <= 8) config pick_config can return."""
    acc = ml = 0
    for R in range(max(1, min_reqs), max_reqs + 1):
        for mq in range(1, 9):
            cfg, _ = pick_config(kind, R, mq, sms)
            if cfg.splits <= 1 or not supports(cfg, group, mq, head_dim):
                continue
            rows = R * kvh * n_row_blocks(cfg, mq, group) * cfg.splits * rows_per_group(cfg)
            ml = max(ml, rows)
            acc = max(acc, rows * head_dim)
    return acc, ml


class DraftAttn:
    """One shared target layer's FP8 shadow as read by its draft layers (sk / sv: [blocks, block_size, KVH, D])."""

    def __init__(self, kind, sk, sv, head_dim, num_heads, num_kv_heads, window, max_reqs, min_reqs, log=None):
        self.kind, self.sk, self.sv = kind, sk, sv
        self.D, self.H, self.KVH, self.window = head_dim, num_heads, num_kv_heads, int(window)
        self.G = num_heads // num_kv_heads
        self.sms = torch.cuda.get_device_properties(sk.device).multi_processor_count
        self.max_reqs, self.min_reqs = int(max_reqs), int(min_reqs)
        acc, ml = workspace_floats(kind, self.KVH, self.G, self.D, self.max_reqs, self.sms, self.min_reqs)
        dev = sk.device
        self.ws = (torch.empty(max(acc, 1), dtype=torch.float32, device=dev),
                   torch.empty(max(ml, 1), dtype=torch.float32, device=dev),
                   torch.empty(max(ml, 1), dtype=torch.float32, device=dev),
                   torch.zeros(1, dtype=torch.int32, device=dev))  # counters: unused (merge="kernel" only)
        self.ws_mb = (acc + 2 * ml) * 4 / 2**20
        self._logged = set()
        self._log = log

    def can_run(self, num_reqs: int, max_q: int) -> bool:
        if not (self.min_reqs <= num_reqs <= self.max_reqs and 1 <= max_q <= 8):
            return False
        if self.kind == "full" and max_q > 1:
            # row blocks of 16 re-read the context per query token: 183 vs 129 us for vLLM 3D at 16 requests x q_len
            # 2-8 (kernels/draft_attn_fp8_patch_check.py); the served lead never takes the full shadow path there
            # (split_k_3d needs num_seqs * q_len <= 112), so these calls stay upstream
            return False
        return supports(pick_config(self.kind, num_reqs, max_q, self.sms)[0], self.G, max_q, self.D)

    def __call__(self, query, out, attn_md, scale, k_scale, v_scale, layer_idx):
        R = attn_md.query_start_loc.shape[0] - 1
        mq = int(attn_md.max_query_len)
        cfg, alt = pick_config(self.kind, R, mq, self.sms)
        rev = alt and (layer_idx % 2 == 1)
        draft_attention_fp8(query, self.sk, self.sv, out, attn_md.block_table, attn_md.seq_lens,
                            attn_md.query_start_loc, mq, self.window, scale, cfg, self.ws, k_scale=k_scale,
                            v_scale=v_scale, reverse=rev)
        key = (cfg._replace(splits=min(cfg.splits, 2)), rev, layer_idx, R <= 16 and mq == 1)
        if self._log is not None and key not in self._logged:  # once per kernel variant / layer (and once <= 16)
            self._logged.add(key)
            self._log.info("g4bench draft_attn_fp8: %s layer %d, %d requests, q_len <= %d -> %s%s", self.kind,
                           layer_idx, R, mq, cfg.name, " (reverse)" if rev else "")
        return out

    def warm(self):
        """Compile every kernel variant pick_config can select (eager, before any CUDA-graph capture) by running it
        on a dummy batch (block table -> page 0, writes go to scratch). Returns the number of variants."""
        seen = {}
        for R in range(self.min_reqs, self.max_reqs + 1):
            for mq in range(1, 9):
                cfg, alt = pick_config(self.kind, R, mq, self.sms)
                if not supports(cfg, self.G, mq, self.D):
                    continue
                for rev in ((False, True) if alt else (False,)):
                    key = (cfg._replace(splits=min(cfg.splits, 2)), rev)
                    seen.setdefault(key, (R, mq))
        dev = self.sk.device
        for (cfg, rev), (R, mq) in seen.items():
            q = torch.zeros((R * mq, self.H, self.D), dtype=torch.bfloat16, device=dev)
            o = torch.empty_like(q)
            cu = torch.arange(R + 1, dtype=torch.int32, device=dev) * mq
            sl = torch.full((R,), 40, dtype=torch.int32, device=dev)
            bt = torch.zeros((R, 4), dtype=torch.int32, device=dev)
            draft_attention_fp8(q, self.sk, self.sv, o, bt, sl, cu, mq, self.window, 1.0, cfg, self.ws, reverse=rev)
        torch.cuda.synchronize(dev)
        return len(seen)
