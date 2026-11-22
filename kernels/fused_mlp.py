"""Fused prefill MLP activation for Gemma 4 12B: act = GELU_tanh(x Wg^T) * (x Wu^T) in ONE BF16 GEMM kernel.

Replaces, at prefill sizes, vLLM's cuBLAS gate_up GEMM (output [M, 30720] BF16) + the separate GELU*mul kernel
(Inductor's ``triton_poi_fused_gelu_mul_slice``). Shapes: x [M, 3840] BF16; w = the MergedColumnParallelLinear weight
[2I, 3840] BF16, rows 0..I-1 gate, I..2I-1 up (I = 15360); out [M, I] BF16. GELU is the tanh form
(``gelu_pytorch_tanh`` -> ``GeluAndMul(approximate="tanh")``), computed as g * sigmoid(2v) == 0.5 g (1 + tanh v),
v = sqrt(2/pi) (g + 0.044715 g^3).

Kernel: Triton (mma.sync on sm_120). Each program owns a [BM, BN] tile of the output; it streams one x tile and TWO
weight tiles per k-step (gate rows n0.., up rows I+n0..), keeps two fp32 accumulators and writes the product in the
epilogue. Work per program = a [BM, 2*BN] tile of the unfused GEMM, so BN=64 matches cuBLAS's 128x128 tile. No
weight repacking. With ROUND the two accumulators are rounded to BF16 before the activation, i.e. the same values the
unfused path feeds its GELU*mul (only the GEMM reduction order differs); then one BF16 rounding of the product.
Grouped (GROUP_M) tile order keeps all row blocks of a weight column block in flight together, so the weight is read
from DRAM about once. PERSISTENT runs min(tiles, SMs*occ) programs that stride over the tile list.

Bench (kernels/fused_mlp_bench.py, D-136): best Triton config 0.87-1.02x of cuBLAS 13.10 + gelu_mul (mma.sync codegen
reaches ~350-375 TFLOPS vs cuBLAS ~370-425), so serving uses the CuTe DSL kernel kernels/cute_gemm/fused_gemm.py
instead (image patch ``fused_mlp``); this file stays as the Triton reference point.
"""

from __future__ import annotations

from typing import NamedTuple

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


class Cfg(NamedTuple):
    bm: int
    bn: int        # output (intermediate) columns per tile; the program reads 2*bn weight rows
    bk: int
    stages: int
    warps: int
    group_m: int = 8
    persistent: bool = False

    @property
    def name(self) -> str:
        return f"m{self.bm}n{self.bn}k{self.bk}s{self.stages}w{self.warps}g{self.group_m}{'p' if self.persistent else ''}"


# --- fused_mlp Triton kernel ---
if triton is not None:
    @triton.jit
    def _fmlp_kernel(x_ptr, w_ptr, o_ptr, M, N, K, sxm, swn, som, num_progs,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
                     PERSISTENT: tl.constexpr, ROUND: tl.constexpr):
        num_m = tl.cdiv(M, BM)
        num_n = N // BN
        num_tiles = num_m * num_n
        per_group = GROUP_M * num_n
        if PERSISTENT:
            start = tl.program_id(0)
            step = num_progs
        else:
            start = tl.program_id(0)
            step = num_tiles
        for tile in range(start, num_tiles, step):
            gid = tile // per_group
            first_m = gid * GROUP_M
            gsz = min(num_m - first_m, GROUP_M)
            pm = first_m + (tile % per_group) % gsz
            pn = (tile % per_group) // gsz
            offs_m = pm * BM + tl.arange(0, BM)
            offs_n = pn * BN + tl.arange(0, BN)
            offs_k = tl.arange(0, BK)
            rows = tl.where(offs_m < M, offs_m, 0).to(tl.int64)   # clamped: unmasked loads, masked store
            a_ptrs = x_ptr + rows[:, None] * sxm + offs_k[None, :]
            g_ptrs = w_ptr + offs_n.to(tl.int64)[:, None] * swn + offs_k[None, :]
            u_ptrs = g_ptrs + N * swn
            acc_g = tl.zeros((BM, BN), dtype=tl.float32)
            acc_u = tl.zeros((BM, BN), dtype=tl.float32)
            for _k in range(0, K, BK):
                a = tl.load(a_ptrs)
                bg = tl.load(g_ptrs)
                bu = tl.load(u_ptrs)
                acc_g = tl.dot(a, tl.trans(bg), acc_g)
                acc_u = tl.dot(a, tl.trans(bu), acc_u)
                a_ptrs += BK
                g_ptrs += BK
                u_ptrs += BK
            if ROUND:
                acc_g = acc_g.to(tl.bfloat16).to(tl.float32)
                acc_u = acc_u.to(tl.bfloat16).to(tl.float32)
            v = 0.7978845608028654 * (acc_g + 0.044715 * acc_g * acc_g * acc_g)
            act = acc_g * acc_u / (1.0 + tl.exp(-2.0 * v))
            o_ptrs = o_ptr + offs_m.to(tl.int64)[:, None] * som + offs_n[None, :]
            tl.store(o_ptrs, act.to(tl.bfloat16), mask=(offs_m < M)[:, None])


def launch(x, w, out, cfg: Cfg, num_sms: int, round_inputs: bool = True, occupancy: int = 1):
    """out[M, I] = GELU_tanh(x @ w[:I].T) * (x @ w[I:].T). x [M, K], w [2I, K], both BF16 row-major (stride(1) == 1)."""
    m, k = x.shape
    n = w.shape[0] // 2
    assert n % cfg.bn == 0 and k % cfg.bk == 0 and x.stride(1) == 1 and w.stride(1) == 1 and out.stride(1) == 1
    tiles = triton.cdiv(m, cfg.bm) * (n // cfg.bn)
    progs = min(tiles, num_sms * occupancy) if cfg.persistent else tiles
    _fmlp_kernel[(progs,)](x, w, out, m, n, k, x.stride(0), w.stride(0), out.stride(0), progs,
                           BM=cfg.bm, BN=cfg.bn, BK=cfg.bk, GROUP_M=cfg.group_m, PERSISTENT=cfg.persistent,
                           ROUND=round_inputs, num_warps=cfg.warps, num_stages=cfg.stages)
    return out
# --- end fused_mlp Triton kernel ---


CONFIGS = [
    Cfg(128, 64, 64, 3, 4), Cfg(128, 64, 64, 3, 8), Cfg(128, 64, 32, 4, 4), Cfg(128, 64, 32, 5, 8),
    Cfg(128, 64, 64, 2, 4), Cfg(128, 128, 32, 3, 8), Cfg(128, 128, 64, 2, 8), Cfg(256, 64, 32, 3, 8),
    Cfg(64, 128, 64, 3, 4), Cfg(64, 64, 64, 4, 4), Cfg(128, 32, 64, 4, 4),
    Cfg(128, 64, 64, 3, 4, persistent=True), Cfg(128, 64, 64, 3, 8, persistent=True),
    Cfg(128, 64, 32, 4, 4, persistent=True), Cfg(128, 128, 32, 3, 8, persistent=True),
]
