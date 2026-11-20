"""Tree verify attention for Gemma 4 on vLLM's paged KV cache (Triton), plus the fp32 torch references.

One decode-verify batch of R requests; request r has T_r tree nodes = query rows cu_q[r]:cu_q[r+1] (node 0 = the
root = last sampled token, see kernels/tree_spec.py). The nodes' own K/V are already in the cache at token indices
ctx_r + i (ctx_r = seq_lens[r] - T_r, written by vLLM's slot mapping before attention runs). Row i attends to
  * committed context keys j in [0, ctx_r), visible iff (window == 0 or pos_i - j < window), pos_i = ctx_r + depth_i
    (causality is automatic: pos_i >= ctx_r > j) - the sliding window is measured by POSITION, not slot index;
  * tree keys ctx_r + k for every ancestor k of i (bit k of anc[row i], 4 x int32 words per row, incl. k = i, 0).
Gemma 4 target shapes (scale 1.0, no attention softcap, BF16 KV):
  global  head_dim 512, 16 q : 1 KV head, full attention      (8 layers, block_size 64 in our runs)
  sliding head_dim 256, 16 q : 8 KV heads, window 1024         (40 layers, block_size 16)
Cache views exactly as TritonAttentionImpl.forward makes them: key_cache / value_cache [num_blocks, block_size,
num_kv_heads, head_dim], arbitrary block/slot/head strides, last dim contiguous; token j of request r lives at
block_table[r, j // block_size], slot j % block_size.

Kernel (`_tree_attn_partial`): one program per (row block, dv block) x split x (request, KV head). Rows are
GQA-packed node-major: row = node * G + g (G = q heads per KV head), so one K/V tile load serves BLOCK_M / G nodes x
all G heads; row blocks of the same (request, KV head, split) are adjacent in the grid and re-read the tile from L2.
  * context part (flash-decoding split-K): [lo, ctx) with lo = max(ctx + min_depth(block) - window + 1, 0) for
    sliding layers, split into num_splits ranges of whole BLOCK_N tiles; paged gather per key through the block
    table; window mask per row; online softmax in exp2, fp32 accumulators, P cast to the KV dtype for the PV MMA
    (as vLLM's kernel does).
  * tree part: keys ctx + [0, T) with the ancestor-bitmask mask (a few BLOCK_N tiles; T <= 128).
  * DIRECT mode (num_splits == 1): one program does context + tree and writes the normalised output (no merge).
    SPLIT mode: splits 0..S-1 do context ranges, split S does the tree keys; each writes unnormalised (acc, m, l)
    partials and bumps an atomic counter; the last split to arrive merges them with a log-sum-exp reduction
    and resets the counter (one launch; empty splits: m = -inf, l = 0).
  * dv split (BLOCK_DV < head_dim): NUM_DV_BLOCKS programs share a row block and each recomputes S = Q K^T over the
    full head dim (only for register-bound shapes; doubles QK work).
CUDA-graph safety: the grid depends only on (R, max_nodes, variant, num_splits); programs whose row block lies past
T_r * G exit; every per-request quantity (T_r, ctx_r, depths, masks) is read on the device; no host sync.

Unverified (authored CPU-only): Triton compile on sm_120 for every variant, register pressure/spills of the
global-layer variants, speed. The bench (kernels/tree_verify_attn_bench.py) checks numerics against
reference_tree_attention and times everything against vLLM's unified_attention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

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

LOG2E = 1.4426950408889634
MASK_WORDS = 4  # 128 nodes


@dataclass(frozen=True)
class Variant:
    name: str
    block_m: int     # packed (node, head) rows per program
    block_n: int     # KV tokens per tile
    block_d: int     # head-dim chunk for Q K^T (== head_dim: Q tile loaded once, kept in registers)
    block_dv: int    # V / output columns per program (< head_dim: dv split)
    num_warps: int
    num_stages: int


GLOBAL_VARIANTS = {v.name: v for v in [
    Variant("g_m32_n32_d512", 32, 32, 512, 512, 8, 1),    # 2 nodes x 16 heads per program, full head dim
    Variant("g_m16_n32_d512", 16, 32, 512, 512, 4, 1),    # 1 node per program (vLLM-like packing) - control
    Variant("g_m64_n32_dv256", 64, 32, 64, 256, 8, 2),    # 4 nodes, Q in 64-wide chunks, 2 dv programs
    Variant("g_m64_n16_dv512", 64, 16, 64, 512, 8, 1),    # 4 nodes, full dv (128 fp32 acc regs/thread: may spill)
    # D-115: row blocks re-read the whole K/V range from L2 (49 nodes = 49 x m16 blocks on the 1-KV-head layer);
    # bigger row blocks with Q kept in registers and only V / output columns split cut that traffic 2-4x.
    Variant("g_m64_n32_d512_dv256", 64, 32, 512, 256, 8, 1),   # 4 nodes, Q in regs, 2 dv programs
    Variant("g_m32_n32_d512_dv256", 32, 32, 512, 256, 4, 1),   # 2 nodes, Q in regs, 2 dv programs
    Variant("g_m128_n16_d512_dv128", 128, 16, 512, 128, 8, 1),  # 8 nodes, Q in regs, 4 dv programs
]}
SLIDING_VARIANTS = {v.name: v for v in [
    Variant("s_m32_n32_d256", 32, 32, 256, 256, 4, 2),    # 16 nodes x 2 heads per program
    Variant("s_m64_n32_d256", 64, 32, 256, 256, 8, 2),    # 32 nodes x 2 heads
    Variant("s_m16_n32_d256", 16, 32, 256, 256, 4, 2),    # 8 nodes x 2 heads
    Variant("s_m64_n64_d256", 64, 64, 64, 256, 8, 2),     # Q in chunks, bigger KV tiles
    Variant("s_m64_n32_d256_dv128", 64, 32, 256, 128, 4, 2),   # 32 nodes, Q in regs, 2 dv programs
    Variant("s_m128_n32_d256_dv128", 128, 32, 256, 128, 8, 2),  # 64 nodes (all of a 49-node tree), 2 dv programs
    Variant("s_m128_n16_d256_dv64", 128, 16, 256, 64, 8, 2),    # 64 nodes, 4 dv programs
]}
DEFAULT_GLOBAL = "g_m32_n32_d512"
DEFAULT_SLIDING = "s_m32_n32_d256"


if triton is not None:
    @triton.jit(do_not_specialize=["num_splits", "min_per"])
    def _tree_attn_partial(
        Q, K, V, BlockTable, SeqLens, CuQ, Depth, Anc,
        Out, PartAcc, PartM, PartL, Counter,
        scale, num_splits, min_per,
        stride_qt, stride_qh,
        stride_kb, stride_ks, stride_kh,
        stride_vb, stride_vs, stride_vh,
        stride_bt, stride_anc,
        stride_ot, stride_oh,
        stride_pa_bh, stride_pa_s, stride_pa_r,
        stride_pm_bh, stride_pm_s,
        KVH: tl.constexpr, G: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_SIZE: tl.constexpr,
        WINDOW: tl.constexpr, DIRECT: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_DV: tl.constexpr,
        NUM_DV_BLOCKS: tl.constexpr, Q_IN_REGS: tl.constexpr, HAS_TREE: tl.constexpr,
    ):
        pid0 = tl.program_id(0)      # (row block, dv block): adjacent programs share K/V tiles through L2
        split = tl.program_id(1)
        bh = tl.program_id(2)
        mb = pid0 // NUM_DV_BLOCKS
        dvb = pid0 % NUM_DV_BLOCKS
        r = bh // KVH
        kvh = bh % KVH

        q_start = tl.load(CuQ + r)
        n_nodes = tl.load(CuQ + r + 1) - q_start
        seq_len = tl.load(SeqLens + r)
        ctx = tl.maximum(seq_len - n_nodes, 0)  # clamp: CUDA-graph capture metadata has seq_lens = 1
        rows = n_nodes * G
        if mb * BLOCK_M >= rows:
            return

        offs_m = mb * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = offs_m < rows
        node = tl.where(row_ok, offs_m // G, 0)
        g = offs_m % G
        tok = (q_start + node).to(tl.int64)
        depth = tl.load(Depth + tok, mask=row_ok, other=0)
        qpos = ctx + depth
        q_rows = Q + tok[:, None] * stride_qt + (kvh * G + g)[:, None] * stride_qh
        offs_dv = dvb * BLOCK_DV + tl.arange(0, BLOCK_DV)
        bt_row = BlockTable + r.to(tl.int64) * stride_bt
        k_head = K + kvh * stride_kh
        v_head = V + kvh * stride_vh

        if Q_IN_REGS:
            offs_dq = tl.arange(0, HEAD_DIM)
            q_all = tl.load(q_rows + offs_dq[None, :], mask=row_ok[:, None], other=0.0)

        # ---- context key range of this program
        hi = ctx
        if WINDOW > 0:
            dmin = tl.min(tl.where(row_ok, depth, 1 << 20), axis=0)
            lo = tl.maximum(ctx + dmin - WINDOW + 1, 0)
        else:
            lo = ctx * 0
        if DIRECT:
            c_start = lo
            c_end = hi
            t_end = n_nodes
        else:
            span = tl.maximum(hi - lo, 0)
            per = tl.maximum((span + num_splits - 1) // num_splits, min_per)  # short contexts: fewer splits
            per = ((per + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
            is_tree = split == num_splits
            c_start = tl.where(is_tree, hi, tl.minimum(lo + split * per, hi))
            c_end = tl.where(is_tree, hi, tl.minimum(c_start + per, hi))
            t_end = tl.where(is_tree, n_nodes, 0)
        if not HAS_TREE:  # context-only rows (draft passes): no tree keys at all
            t_end = t_end * 0

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)

        # ---- committed context (window mask only)
        for n0 in range(c_start, c_end, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            n_ok = offs_n < c_end
            blk = tl.load(bt_row + offs_n // BLOCK_SIZE, mask=n_ok, other=0).to(tl.int64)
            slot = (offs_n % BLOCK_SIZE).to(tl.int64)
            k_off = blk * stride_kb + slot * stride_ks
            v_off = blk * stride_vb + slot * stride_vs
            if Q_IN_REGS:
                kt = tl.load(k_head + k_off[None, :] + offs_dq[:, None], mask=n_ok[None, :], other=0.0)
                s = tl.dot(q_all, kt)
            else:
                s = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
                for d0 in range(0, HEAD_DIM, BLOCK_D):
                    offs_d = d0 + tl.arange(0, BLOCK_D)
                    qc = tl.load(q_rows + offs_d[None, :], mask=row_ok[:, None], other=0.0)
                    kc = tl.load(k_head + k_off[None, :] + offs_d[:, None], mask=n_ok[None, :], other=0.0)
                    s += tl.dot(qc, kc)
            s = s * scale
            valid = row_ok[:, None] & n_ok[None, :]
            if WINDOW > 0:
                valid = valid & ((qpos[:, None] - offs_n[None, :]) < WINDOW)
            s = tl.where(valid, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2((m_i - m_safe) * 1.4426950408889634)
            p = tl.exp2((s - m_safe[:, None]) * 1.4426950408889634)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            vt = tl.load(v_head + v_off[:, None] + offs_dv[None, :], mask=n_ok[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(vt.dtype), vt)
            m_i = m_new

        # ---- tree nodes (ancestor bitmask); keys ctx + k, k in [0, n_nodes)
        for k0 in range(0, t_end, BLOCK_N):
            offs_k = k0 + tl.arange(0, BLOCK_N)
            j = ctx + offs_k
            k_ok = (offs_k < t_end) & (j < seq_len)
            blk = tl.load(bt_row + j // BLOCK_SIZE, mask=k_ok, other=0).to(tl.int64)
            slot = (j % BLOCK_SIZE).to(tl.int64)
            k_off = blk * stride_kb + slot * stride_ks
            v_off = blk * stride_vb + slot * stride_vs
            if Q_IN_REGS:
                kt = tl.load(k_head + k_off[None, :] + offs_dq[:, None], mask=k_ok[None, :], other=0.0)
                s = tl.dot(q_all, kt)
            else:
                s = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
                for d0 in range(0, HEAD_DIM, BLOCK_D):
                    offs_d = d0 + tl.arange(0, BLOCK_D)
                    qc = tl.load(q_rows + offs_d[None, :], mask=row_ok[:, None], other=0.0)
                    kc = tl.load(k_head + k_off[None, :] + offs_d[:, None], mask=k_ok[None, :], other=0.0)
                    s += tl.dot(qc, kc)
            s = s * scale
            both = row_ok[:, None] & k_ok[None, :]
            word = tl.load(Anc + tok[:, None] * stride_anc + (offs_k // 32)[None, :], mask=both, other=0)
            bit = (word >> (offs_k % 32)[None, :]) & 1
            s = tl.where(both & (bit != 0), s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2((m_i - m_safe) * 1.4426950408889634)
            p = tl.exp2((s - m_safe[:, None]) * 1.4426950408889634)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            vt = tl.load(v_head + v_off[:, None] + offs_dv[None, :], mask=k_ok[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(vt.dtype), vt)
            m_i = m_new

        if DIRECT:
            o = acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]
            o_ptr = Out + tok[:, None] * stride_ot + (kvh * G + g)[:, None] * stride_oh + offs_dv[None, :]
            tl.store(o_ptr, o.to(Out.dtype.element_ty), mask=row_ok[:, None])
        else:
            pa = PartAcc + bh.to(tl.int64) * stride_pa_bh
            pa_rows = offs_m[:, None] * stride_pa_r + offs_dv[None, :]
            # rows of an empty split (l == 0) skip the acc store; the merge skips their acc load
            tl.store(pa + split * stride_pa_s + pa_rows, acc, mask=(row_ok & (l_i > 0.0))[:, None])
            pm = PartM + bh.to(tl.int64) * stride_pm_bh + offs_m
            pl = PartL + bh.to(tl.int64) * stride_pm_bh + offs_m
            tl.store(pm + split * stride_pm_s, m_i, mask=row_ok)  # every dv block stores the same m / l
            tl.store(pl + split * stride_pm_s, l_i, mask=row_ok)
            # The last split of this (request, KV head, row block, dv block) to arrive merges all partials (no
            # merge launch). acq_rel: the other splits store their partials before their increment, which
            # happens-before this program's loads. The merger resets the counter (CUDA-graph replay safe).
            n_parts = num_splits + 1
            cidx = bh * tl.num_programs(0) + pid0
            prev = tl.atomic_add(Counter + cidx, 1, sem="acq_rel")
            if prev == n_parts - 1:
                m_max = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
                for sp in range(0, n_parts):
                    m_max = tl.maximum(m_max, tl.load(pm + sp * stride_pm_s, mask=row_ok, other=float("-inf")))
                m_ref = tl.where(m_max == float("-inf"), 0.0, m_max)
                l_tot = tl.zeros([BLOCK_M], dtype=tl.float32)
                o = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
                for sp in range(0, n_parts):
                    m_s = tl.load(pm + sp * stride_pm_s, mask=row_ok, other=float("-inf"))
                    l_s = tl.load(pl + sp * stride_pm_s, mask=row_ok, other=0.0)
                    w = tl.exp2((m_s - m_ref) * 1.4426950408889634)
                    l_tot += l_s * w
                    o += tl.load(pa + sp * stride_pa_s + pa_rows, mask=(row_ok & (l_s > 0.0))[:, None],
                                 other=0.0) * w[:, None]
                o = o / tl.where(l_tot > 0.0, l_tot, 1.0)[:, None]
                o_ptr = Out + tok[:, None] * stride_ot + (kvh * G + g)[:, None] * stride_oh + offs_dv[None, :]
                tl.store(o_ptr, o.to(Out.dtype.element_ty), mask=row_ok[:, None])
                tl.atomic_xchg(Counter + cidx, 0)


# ----------------------------------------------------------------------------------------------- host side
def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def rows_padded(max_nodes: int, group: int, v: Variant) -> int:
    return cdiv(max_nodes * group, v.block_m) * v.block_m


def _pow2_floor(x: int) -> int:
    return 1 << (max(int(x), 1).bit_length() - 1)


def choose_num_splits(num_reqs: int, num_kv_heads: int, ctx_span: int, max_nodes: int, group: int, head_dim: int,
                      v: Variant, target_programs: int) -> int:
    """Context split count (1 = DIRECT). Want num_reqs * KV heads * row blocks * dv blocks * splits >= target
    (~2 x SMs), but keep >= max(BLOCK_N, 2 x padded rows) context tokens per split so the fp32 partials (rows x
    head_dim x 4 B per split) stay well under the K/V bytes the split reads. Power of two."""
    progs = num_reqs * num_kv_heads * cdiv(max_nodes * group, v.block_m) * (head_dim // v.block_dv)
    want = 1 << max(0, math.ceil(math.log2(max(1, math.ceil(target_programs / max(progs, 1))))))
    min_tok = max(v.block_n, 2 * rows_padded(max_nodes, group, v))
    cap = _pow2_floor(max(1, ctx_span // min_tok))
    return max(1, min(want, cap))


def alloc_workspace(num_reqs: int, num_kv_heads: int, num_splits: int, max_nodes: int, group: int, head_dim: int,
                    v: Variant, device):
    """(part_acc [R*KVH, S+1, rows_pad, D], part_m / part_l [R*KVH, S+1, rows_pad] fp32, counters int32 zeros
    [R*KVH * row blocks * dv blocks]); None for DIRECT. The counters must start at zero; the kernel leaves them at
    zero, so one workspace serves any number of launches / graph replays (one launch at a time)."""
    if num_splits <= 1:
        return None
    rp = rows_padded(max_nodes, group, v)
    bh = num_reqs * num_kv_heads
    n_prog0 = cdiv(max_nodes * group, v.block_m) * (head_dim // v.block_dv)
    return (torch.empty((bh, num_splits + 1, rp, head_dim), dtype=torch.float32, device=device),
            torch.empty((bh, num_splits + 1, rp), dtype=torch.float32, device=device),
            torch.empty((bh, num_splits + 1, rp), dtype=torch.float32, device=device),
            torch.zeros(bh * n_prog0, dtype=torch.int32, device=device))


def tree_verify_attention(q, key_cache, value_cache, block_table, seq_lens, cu_q, depth, anc, out, scale: float,
                          window: int, max_nodes: int, num_splits: int, variant: Variant, workspace=None,
                          min_split_tokens: int = 0, has_tree: bool = True):
    """q [rows, H, D]; key_cache / value_cache [num_blocks, block_size, KVH, D] (last dim contiguous);
    block_table [R, max_blocks] int32; seq_lens [R] int32 (= ctx + T_r); cu_q [R + 1] int32; depth [rows] int32;
    anc [rows, MASK_WORDS] int32; out [rows, H, D]. max_nodes >= every T_r (static per CUDA graph).
    Requires window == 0 or window > max_nodes (tree keys always inside the window). min_split_tokens: SPLIT mode
    uses at least this many context tokens per split (computed on the device from each request's context), so a
    fixed, CUDA-graph-baked num_splits degrades to fewer active splits on short contexts. One launch in both modes
    (SPLIT merges in the last-arriving split program). has_tree=False: context keys only (the draft's rows: T rows
    of a request at position ctx + depth with depth = -1 read [0, ctx), K/V once for all of them)."""
    rows_total, num_heads, head_dim = q.shape
    num_reqs = block_table.shape[0]
    block_size, num_kv_heads = key_cache.shape[1], key_cache.shape[2]
    assert num_heads % num_kv_heads == 0 and max_nodes <= 32 * anc.shape[1]
    assert window == 0 or window > max_nodes
    assert q.stride(2) == 1 and key_cache.stride(3) == 1 and value_cache.stride(3) == 1 and out.stride(2) == 1
    assert head_dim % variant.block_dv == 0 and head_dim % variant.block_d == 0
    group = num_heads // num_kv_heads
    n_dv = head_dim // variant.block_dv
    n_mb = cdiv(max_nodes * group, variant.block_m)
    direct = num_splits <= 1
    if direct:
        pa = pm = pl = cnt = out
        spa, spm = (0, 0, 0), (0, 0)
    else:
        assert workspace is not None, "SPLIT mode needs alloc_workspace(...)"
        pa, pm, pl, cnt = workspace
        assert pa.shape[1] >= num_splits + 1 and pa.shape[2] >= n_mb * variant.block_m
        assert pa.shape[0] >= num_reqs * num_kv_heads and cnt.numel() >= num_reqs * num_kv_heads * n_mb * n_dv
        spa = (pa.stride(0), pa.stride(1), pa.stride(2))
        spm = (pm.stride(0), pm.stride(1))
    grid = (n_mb * n_dv, 1 if direct else num_splits + 1, num_reqs * num_kv_heads)
    _tree_attn_partial[grid](
        q, key_cache, value_cache, block_table, seq_lens, cu_q, depth, anc,
        out, pa, pm, pl, cnt,
        float(scale), int(num_splits), int(min_split_tokens),
        q.stride(0), q.stride(1),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
        block_table.stride(0), anc.stride(0),
        out.stride(0), out.stride(1),
        spa[0], spa[1], spa[2],
        spm[0], spm[1],
        KVH=num_kv_heads, G=group, HEAD_DIM=head_dim, BLOCK_SIZE=block_size,
        WINDOW=int(window), DIRECT=direct,
        BLOCK_M=variant.block_m, BLOCK_N=variant.block_n, BLOCK_D=variant.block_d, BLOCK_DV=variant.block_dv,
        NUM_DV_BLOCKS=n_dv, Q_IN_REGS=variant.block_d == head_dim, HAS_TREE=bool(has_tree),
        num_warps=variant.num_warps, num_stages=variant.num_stages,
    )
    return out


def split_ranges_py(ctx: int, min_depth: int, window: int, num_splits: int, block_n: int,
                    min_per: int = 0) -> list[tuple[int, int]]:
    """Python twin of the kernel's context split math (DIRECT: one range). Used by the CPU tests."""
    lo = max(ctx + min_depth - window + 1, 0) if window > 0 else 0
    hi = ctx
    if num_splits <= 1:
        return [(lo, hi)]
    span = max(hi - lo, 0)
    per = max(cdiv(span, num_splits) if span else 0, min_per)
    per = cdiv(per, block_n) * block_n
    out = []
    for s in range(num_splits):
        a = min(lo + s * per, hi)
        out.append((a, min(a + per, hi)))
    return out


# ----------------------------------------------------------------------------------------------- references
def gather_request_kv(key_cache, value_cache, block_table_row, n_tokens: int):
    """Dense [n_tokens, KVH, D] K and V of one request from the paged cache (any device)."""
    bs = key_cache.shape[1]
    j = torch.arange(n_tokens, device=key_cache.device)
    blk = block_table_row.long()[j // bs]
    return key_cache[blk, j % bs], value_cache[blk, j % bs]


def tree_mask_dense(ctx: int, depth_rows, anc_rows, window: int):
    """Boolean [T, ctx + T] visibility for one request (rows = its nodes)."""
    T = depth_rows.shape[0]
    dev = depth_rows.device
    qpos = ctx + depth_rows.long()
    j = torch.arange(ctx, device=dev)
    m_ctx = torch.ones(T, ctx, dtype=torch.bool, device=dev)
    if window > 0:
        m_ctx = (qpos[:, None] - j[None, :]) < window
    k = torch.arange(T, device=dev)
    words = anc_rows.long() & 0xFFFFFFFF
    bits = (words[:, k // 32] >> (k % 32)[None, :]) & 1
    return torch.cat([m_ctx, bits.bool()], dim=1)


def reference_tree_attention(q, key_cache, value_cache, block_table, seq_lens, cu_q, depth, anc, scale: float,
                             window: int):
    """fp32 torch reference with the kernel's semantics; returns [rows, H, D] fp32."""
    rows, H, D = q.shape
    out = torch.zeros(rows, H, D, dtype=torch.float32, device=q.device)
    cu = [int(x) for x in cu_q.tolist()]
    for r in range(len(cu) - 1):
        a, b = cu[r], cu[r + 1]
        T = b - a
        if T == 0:
            continue
        sl = int(seq_lens[r])
        ctx = sl - T
        k, v = gather_request_kv(key_cache, value_cache, block_table[r], sl)
        group = H // k.shape[1]
        k = k.float().repeat_interleave(group, dim=1)
        v = v.float().repeat_interleave(group, dim=1)
        s = torch.einsum("thd,shd->hts", q[a:b].float(), k) * scale
        mask = tree_mask_dense(ctx, depth[a:b], anc[a:b], window)
        s = s.masked_fill(~mask[None], float("-inf"))
        out[a:b] = torch.einsum("hts,shd->thd", torch.softmax(s, dim=-1), v)
    return out


def naive_tree_attention(q, key_cache, value_cache, block_table, seq_lens, cu_q, parents, scale: float,
                         window: int):
    """Independent per-node loop (fp64): each node's key list built from its explicit ancestor chain (parents[r]
    = python list of parent indices of request r) - checks reference_tree_attention and the bitmask encoding."""
    rows, H, D = q.shape
    out = torch.zeros(rows, H, D, dtype=torch.float64)
    cu = [int(x) for x in cu_q.tolist()]
    bs = key_cache.shape[1]
    for r in range(len(cu) - 1):
        par = parents[r]
        T = cu[r + 1] - cu[r]
        ctx = int(seq_lens[r]) - T
        for i in range(T):
            d, anc, x = 0, [], i
            while x != -1:
                anc.append(x)
                x = par[x]
                d += 1
            depth = d - 1
            pos = ctx + depth
            keys = [j for j in range(ctx) if window == 0 or pos - j < window] + [ctx + k for k in sorted(anc)]
            ks = torch.stack([key_cache[int(block_table[r, j // bs]), j % bs] for j in keys]).double()
            vs = torch.stack([value_cache[int(block_table[r, j // bs]), j % bs] for j in keys]).double()
            for h in range(H):
                kvh = h // (H // ks.shape[1])
                sc = (ks[:, kvh] @ q[cu[r] + i, h].double()) * scale
                p = torch.softmax(sc, dim=0)
                out[cu[r] + i, h] = p @ vs[:, kvh]
    return out


def reference_causal_chain(q, key_cache, value_cache, block_table, seq_lens, q_len: int, scale: float, window: int):
    """vLLM's chain verify semantics (uniform q_len, causal, window by position = slot): for the chain check."""
    rows, H, D = q.shape
    out = torch.zeros(rows, H, D, dtype=torch.float32, device=q.device)
    for r in range(block_table.shape[0]):
        sl = int(seq_lens[r])
        k, v = gather_request_kv(key_cache, value_cache, block_table[r], sl)
        group = H // k.shape[1]
        k = k.float().repeat_interleave(group, dim=1)
        v = v.float().repeat_interleave(group, dim=1)
        qb = q[r * q_len:(r + 1) * q_len].float()
        s = torch.einsum("thd,shd->hts", qb, k) * scale
        qpos = (sl - q_len) + torch.arange(q_len, device=q.device)
        kpos = torch.arange(sl, device=q.device)
        mask = kpos[None, :] <= qpos[:, None]
        if window > 0:
            mask &= (qpos[:, None] - kpos[None, :]) < window
        s = s.masked_fill(~mask[None], float("-inf"))
        out[r * q_len:(r + 1) * q_len] = torch.einsum("hts,shd->thd", torch.softmax(s, dim=-1), v)
    return out
