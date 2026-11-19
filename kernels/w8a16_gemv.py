"""W8A16 weight-only GEMM for small M: y[M, N] = x[M, K] (bf16/fp16) @ (q[N, K] (fp8 e4m3fn) * s[N] (fp32))^T.

Used by the ``mtp_draft_fp8`` image patch (``G4_DRAFT_FP8=w8a16``, loaded by path at serving time) and timed by
``kernels/w8a16_gemv_bench.py``. Importable as a plain module; Triton and CUDA are only needed to launch.

Why: the Gemma 4 MTP draft runs 18 linears per draft pass at M = running requests (1..64, padded to CUDA-graph
sizes). They are weight-read bound. The FP8xFP8 CUTLASS path (D-088) halves the bytes but adds a per-token
activation-quant launch per linear and was 0.99x at c=1. This kernel reads FP8 weights, upcasts them in registers and
keeps the activations in BF16: one launch per linear, no activation quantization, half the BF16 weight bytes.

Layout: ``q`` is the FP8 weight [N, K] row-major (contiguous along K; exactly ``quantize_weight``'s output, i.e. the
transpose of the patch's ``layer.weight`` [K, N] column-major view, so no copy). Each program streams BLOCK_N rows x
BLOCK_K contiguous bytes per step (128/256 B row segments, 16 B vector loads). ``s`` is the fp32 per-output-channel
scale [N] (or [N, 1]); it is applied once in the epilogue, so partial sums stay unscaled.

Tiling (grid = (cdiv(N, BLOCK_N), SPLIT, cdiv(M, BLOCK_M))):
  * every program loads its weight tile once and uses it for all BLOCK_M rows of x;
  * "gemv" configs (M == 1): CUDA-core FMAs into a [BLOCK_M, BLOCK_N, BLOCK_K] fp32 register accumulator, reduced
    over K once at the end (no per-step shuffles); fp8 -> fp32 convert in registers;
  * "dot" configs (M >= 2): fp8 -> bf16 (exact: e4m3 fits in bf16) in registers and ``tl.dot`` with fp32
    accumulation, x rows padded to BLOCK_M with zeros (tensor-core math is free at these sizes; the kernel is
    bandwidth-bound);
  * split-K: when N-tiles alone cannot fill the GPU, K is split into SPLIT chunks (whole BLOCK_K blocks) so there are
    ~TARGET_WAVES x num_SMs programs. Reduction is a single-launch serial fix-up: each split stores its fp32 partial
    into a persistent workspace, does a release/acquire atomic increment on a per-tile counter, and the last arriving
    program sums the SPLIT partials in fixed order j = 0..SPLIT-1 (deterministic), applies the scale, writes the
    output and resets the counter to 0 (so the next launch, incl. CUDA-graph replays, starts from zero). Split-K is
    only used for M <= 64 (one M tile); larger M uses SPLIT = 1 and tiles M instead (no workspace).

Configs (no autotune at serving time; launch grid is a pure function of (M, N, K, num_SMs)):
  M == 1        gemv  BLOCK_M 1,  BLOCK_N 16, BLOCK_K 256, 4 warps
  2 <= M <= 16  dot   BLOCK_M 16, BLOCK_N 32, BLOCK_K 128, 4 warps, 4 stages
  17 <= M <= 32 dot   BLOCK_M 32, BLOCK_N 32, BLOCK_K 128, 4 warps, 4 stages
  M >= 33       dot   BLOCK_M 64, BLOCK_N 64, BLOCK_K 128, 4 warps, 3 stages (M > 64: M-tiled, SPLIT = 1)
These are first guesses (CPU-only authoring); w8a16_gemv_bench.py sweeps alternatives per M bucket.

CUDA graphs / torch.compile: the launch is wrapped in the custom op ``torch.ops.g4w8a16.linear`` (fake impl returns
an empty [M, N] tensor), so dynamo treats it as opaque. The op allocates only its output; workspace and counters are
allocated by ``ensure_workspace`` before capture (raises instead of allocating if they are too small).
"""

from __future__ import annotations

import functools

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

OP_NAMESPACE, OP_NAME = "g4w8a16", "linear"
TARGET_WAVES = 2       # aim for >= TARGET_WAVES * num_SMs programs per launch
MAX_SPLIT = 16
SPLIT_MAX_M = 64       # split-K only while one M tile covers all rows
PARTIAL_DIV = 8        # SPLIT <= K // (PARTIAL_DIV * M): fp32 partials stay <= half the fp8 weight bytes

# name -> (gemv|dot, BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages)
CONFIGS = {
    "gemv_m1": ("gemv", 1, 16, 256, 4, 1),
    "dot_m16": ("dot", 16, 32, 128, 4, 4),
    "dot_m32": ("dot", 32, 32, 128, 4, 4),
    "dot_m64": ("dot", 64, 64, 128, 4, 3),
}


def config_for(m: int) -> str:
    """Default config name for M rows (the M-bucket table in the module docstring)."""
    if m <= 1:
        return "gemv_m1"
    if m <= 16:
        return "dot_m16"
    if m <= 32:
        return "dot_m32"
    return "dot_m64"


def _block_k(cfg: tuple, k: int) -> int:
    bk = cfg[3]
    while bk > 16 and k % bk:
        bk //= 2
    if k % bk:
        raise ValueError(f"w8a16: K={k} must be a multiple of 16")
    return bk


@functools.lru_cache(maxsize=4096)
def plan(m: int, n: int, k: int, num_sms: int, cfg_name: str | None = None) -> dict:
    """Launch plan for one call: config, BLOCK_K actually used, grid, SPLIT and K-blocks per split. Pure function."""
    name = cfg_name or config_for(m)
    cfg = CONFIGS[name]
    kind, bm, bn, _, warps, stages = cfg
    bk = _block_k(cfg, k)
    n_tiles = -(-n // bn)
    m_tiles = max(1, -(-m // bm))
    nkb = k // bk
    split = 1
    if m_tiles == 1 and m <= SPLIT_MAX_M:
        want = -(-TARGET_WAVES * num_sms // n_tiles)
        cap = max(1, min(MAX_SPLIT, k // (PARTIAL_DIV * max(m, 1)), nkb))
        split = max(1, min(want, cap))
    kbps = -(-nkb // split)
    split = -(-nkb // kbps)  # every split gets >= 1 K block
    return {"config": name, "kind": kind, "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "num_warps": warps,
            "num_stages": stages, "split": split, "kb_per_split": kbps, "grid": (n_tiles, split, m_tiles),
            "ws_elems": split * m * n if split > 1 else 0, "tiles": n_tiles * m_tiles if split > 1 else 0}


def workspace_need(shapes, num_sms: int, max_m: int = SPLIT_MAX_M, configs=None) -> tuple[int, int]:
    """(fp32 workspace elements, counters) covering every [N, K] in ``shapes`` for M in 1..max_m."""
    ws = tiles = 0
    for n, k in shapes:
        for m in range(1, max_m + 1):
            for c in (configs or [None]):
                p = plan(m, n, k, num_sms, c)
                ws, tiles = max(ws, p["ws_elems"]), max(tiles, p["tiles"])
    return ws, tiles


# --------------------------------------------------------------------------------------------------------- kernel
if triton is not None:
    @triton.jit(do_not_specialize=["M", "stride_xm", "SPLIT", "KB_PER_SPLIT"])
    def _w8a16_kernel(X, W, S, Y, WS, CNT, M, N, K, stride_xm, SPLIT, KB_PER_SPLIT,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, USE_DOT: tl.constexpr,
                      EVEN_N: tl.constexpr):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_m = tl.program_id(2)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < M
        n_mask = offs_n < N
        rk = tl.arange(0, BLOCK_K)
        kb0 = pid_k * KB_PER_SPLIT
        kb1 = tl.minimum(kb0 + KB_PER_SPLIT, K // BLOCK_K)
        x_ptrs = X + offs_m[:, None].to(tl.int64) * stride_xm + (kb0 * BLOCK_K + rk)[None, :]
        w_ptrs = W + offs_n[:, None].to(tl.int64) * K + (kb0 * BLOCK_K + rk)[None, :]
        if USE_DOT:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for _ in range(kb0, kb1):
                x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
                if EVEN_N:
                    w = tl.load(w_ptrs)
                else:
                    w = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
                acc = tl.dot(x, tl.trans(w.to(x.dtype)), acc)        # e4m3 -> bf16/fp16 is exact
                x_ptrs += BLOCK_K
                w_ptrs += BLOCK_K
        else:
            acc3 = tl.zeros((BLOCK_M, BLOCK_N, BLOCK_K), dtype=tl.float32)
            for _ in range(kb0, kb1):
                x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
                if EVEN_N:
                    w = tl.load(w_ptrs).to(tl.float32)
                else:
                    w = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                acc3 += x[:, None, :] * w[None, :, :]
                x_ptrs += BLOCK_K
                w_ptrs += BLOCK_K
            acc = tl.sum(acc3, axis=2)
        s = tl.load(S + offs_n, mask=n_mask, other=0.0)
        out_mask = m_mask[:, None] & n_mask[None, :]
        y_ptrs = Y + offs_m[:, None].to(tl.int64) * N + offs_n[None, :]
        if SPLIT == 1:
            tl.store(y_ptrs, (acc * s[None, :]).to(Y.dtype.element_ty), mask=out_mask)
        else:
            row = offs_m[:, None].to(tl.int64) * N + offs_n[None, :]
            tl.store(WS + pid_k.to(tl.int64) * M * N + row, acc, mask=out_mask)
            tl.debug_barrier()  # every thread's partial is stored before thread 0's release below
            tile = pid_m * tl.num_programs(0) + pid_n
            prev = tl.atomic_add(CNT + tile, 1, sem="acq_rel", scope="gpu")
            if prev == SPLIT - 1:  # last split of this tile: deterministic fixed-order reduction
                tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for j in range(0, SPLIT):
                    tot += tl.load(WS + j * M * N + row, mask=out_mask, other=0.0, cache_modifier=".cg")
                tl.store(y_ptrs, (tot * s[None, :]).to(Y.dtype.element_ty), mask=out_mask)
                tl.atomic_xchg(CNT + tile, 0)  # ready for the next launch / graph replay
else:
    _w8a16_kernel = None


# ------------------------------------------------------------------------------------------------------ workspace
_WS: dict = {}       # device index -> (fp32 workspace, int32 counters)


@functools.lru_cache(maxsize=16)
def num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def ensure_workspace(device, shapes, configs=None) -> tuple[int, int]:
    """Allocate (or grow) the split-K workspace + zeroed counters for ``shapes`` on ``device``. Call before any CUDA
    graph capture. Returns (workspace elements, counters)."""
    dev = torch.device(device)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    need_ws, need_cnt = workspace_need(list(shapes), num_sms(idx), configs=configs)
    ws, cnt = _WS.get(idx, (None, None))
    if ws is None or ws.numel() < need_ws or cnt.numel() < need_cnt:
        ws_n = max(need_ws, 1, 0 if ws is None else ws.numel())
        cnt_n = max(need_cnt, 1, 0 if cnt is None else cnt.numel())
        _WS[idx] = (torch.empty(ws_n, dtype=torch.float32, device=dev), torch.zeros(cnt_n, dtype=torch.int32,
                                                                                   device=dev))
    return need_ws, need_cnt


def launch(x, q, s, cfg_name: str | None = None, out=None):
    """Raw launch (no custom op): x [M, K] bf16/fp16 (row stride free, K contiguous), q [N, K] fp8 contiguous,
    s fp32 [N] / [N, 1]. Returns y [M, N] in x.dtype."""
    if _w8a16_kernel is None:
        raise RuntimeError(f"w8a16: triton unavailable ({TRITON_ERR})")
    M, K = x.shape
    N = q.shape[0]
    if q.shape[1] != K or not q.is_contiguous() or s.numel() != N:
        raise ValueError(f"w8a16: bad operands x{tuple(x.shape)} q{tuple(q.shape)} s{tuple(s.shape)}")
    if x.stride(-1) != 1:
        x = x.contiguous()
    y = torch.empty((M, N), dtype=x.dtype, device=x.device) if out is None else out
    if M == 0:
        return y
    idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
    p = plan(M, N, K, num_sms(idx), cfg_name)
    ws, cnt = _WS.get(idx, (None, None))
    if p["split"] > 1 and ws is not None and (ws.numel() < p["ws_elems"] or cnt.numel() < p["tiles"]):
        raise RuntimeError(f"w8a16: split-K workspace too small for M={M} N={N} K={K}; call ensure_workspace first")
    if ws is None:
        raise RuntimeError("w8a16: no workspace on this device; call ensure_workspace before the first launch")
    _w8a16_kernel[p["grid"]](x, q, s, y, ws, cnt, M, N, K, x.stride(0), p["split"], p["kb_per_split"],
                             BLOCK_M=p["BLOCK_M"], BLOCK_N=p["BLOCK_N"], BLOCK_K=p["BLOCK_K"],
                             USE_DOT=p["kind"] == "dot", EVEN_N=N % p["BLOCK_N"] == 0, num_warps=p["num_warps"], num_stages=p["num_stages"])
    return y


# ------------------------------------------------------------------------------------------------------ custom op
def fake_linear(x, q, s):
    """Shape/dtype-only impl (FakeTensor / meta): [M, N] in x.dtype."""
    return x.new_empty((x.shape[0], q.shape[0]))


_OP = None


def get_op():
    """``torch.ops.g4w8a16.linear``; registered once per process (a second load of this file by another module name
    reuses the existing registration)."""
    global _OP
    if _OP is not None:
        return _OP
    try:
        _OP = getattr(getattr(torch.ops, OP_NAMESPACE), OP_NAME)
        return _OP
    except (AttributeError, RuntimeError):
        pass

    @torch.library.custom_op(f"{OP_NAMESPACE}::{OP_NAME}", mutates_args=())
    def _linear(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return launch(x, q, s)

    _linear.register_fake(fake_linear)
    _OP = getattr(getattr(torch.ops, OP_NAMESPACE), OP_NAME)
    return _OP


_HYB = None


def get_hybrid_op():
    """``torch.ops.g4w8a16.linear_hybrid(x, q, s, w, max_m)`` (D-089): the W8A16 kernel for M <= max_m rows, cuBLAS BF16
    (``F.linear(x, w)``) above, where the bench showed W8A16 losing (M = 64). The M test runs inside the opaque op, so
    torch.compile never branches on the batch size and each captured CUDA graph bakes in the kernel for its size."""
    global _HYB
    if _HYB is not None:
        return _HYB
    ns = getattr(torch.ops, OP_NAMESPACE)
    if hasattr(ns, "linear_hybrid"):
        _HYB = ns.linear_hybrid
        return _HYB
    get_op()

    @torch.library.custom_op(f"{OP_NAMESPACE}::linear_hybrid", mutates_args=())
    def _hybrid(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, w: torch.Tensor, max_m: int) -> torch.Tensor:
        if x.shape[0] > max_m:
            return torch.nn.functional.linear(x, w)
        return launch(x, q, s)

    @_hybrid.register_fake
    def _(x, q, s, w, max_m):
        return fake_linear(x, q, s)

    _HYB = ns.linear_hybrid
    return _HYB


def w8a16_linear(x2, q, s):
    """y = x2 @ (q * s)^T through the custom op (one kernel launch). x2 [M, K], q [N, K] fp8, s fp32."""
    return get_op()(x2, q, s)


def reference(x, q, s):
    """fp32 reference with the same operands: x @ (q * s)^T, rounded to x.dtype."""
    return (x.float() @ (q.float() * s.reshape(-1, 1).float()).t()).to(x.dtype)
