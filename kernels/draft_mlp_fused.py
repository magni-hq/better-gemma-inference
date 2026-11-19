"""Fused W8A16 gated MLP for the Gemma 4 MTP draft: y = down( GELU_tanh(x Wg^T) * (x Wu^T) ), FP8 weights, BF16 x.

Used by the ``mtp_draft_fp8`` image patch (``G4_DRAFT_FP8=w8a16`` + ``G4_DRAFT_FUSED_MLP``, loaded by path at serving
time) and timed by ``kernels/draft_mlp_fused_bench.py``. Importable as a plain module (CPU tests); Triton and CUDA are
only needed to launch. Builds on ``kernels/w8a16_gemv.py`` (loaded as module ``g4_w8a16_gemv``, the name the patch
and the benches use), whose down-projection launch and split-K scheme it reuses.

Shapes (google/gemma-4-12B-it-assistant, every draft layer): x [M, 1024]; gate_up q [16384, 1024] fp8 e4m3fn row-major
(rows 0..8191 = gate, 8192..16383 = up: vLLM ``MergedColumnParallelLinear([I] * 2)`` + ``GeluAndMul`` which takes
``gelu(x[..., :d]) * x[..., d:]``), per-row fp32 scale [16384(, 1)]; down q [1024, 8192], scale [1024(, 1)]. GELU is the
tanh approximation (config ``hidden_activation: gelu_pytorch_tanh`` -> ``GeluAndMul(approximate="tanh")``, vLLM
v0.33.0 layers/activation.py 845-848), computed as g * sigmoid(2u) == 0.5 g (1 + tanh u), u = sqrt(2/pi)(g + 0.044715 g^3).

Unfused today (D-104 trace, per layer at 1 row): W8A16 gate_up 15.5 us -> gelu_tanh_and_mul 1.3 us -> W8A16 down
9.2 us: three launches, and the [M, 16384] BF16 gate_up output makes a round trip through memory.

Two modes (both CUDA-graph safe: no host sync, grid a pure function of the shape, workspace allocated before capture):
  "two"    (default) two launches. Kernel 1 computes, per program, BLOCK_N intermediate columns: it streams the
           matching gate rows AND up rows (two weight tiles, one x tile), keeps both accumulators in fp32 and applies
           the scales and GELU_tanh * up in the epilogue, writing only the activated intermediate h [M, 8192] BF16
           (= the down GEMV's operand, rounded once, where the unfused path rounds gate_up and h). Split-K (rarely
           used at these shapes: 8192/BLOCK_N tiles already fill 188 SMs) stores both partials and the last-arriving
           split runs the same epilogue (fixed-order sum, deterministic, self-resetting counters, as in w8a16_gemv).
           Kernel 2 is the existing W8A16 launch on h (w8a16_gemv.launch). Saves the gelu launch and the 2x-wide
           intermediate round trip; no inter-program waiting, nothing that can deadlock.
  "single" one launch, 1-D grid of P1 gate_up programs followed by P2 down programs. Down programs spin (volatile
           load, then one acquire) on a done-counter that every gate_up program increments (release) after storing
           its h slice; the last down program past the barrier resets it. Forward progress relies on the hardware
           dispatching thread blocks of a 1-D grid in increasing order (a down block only becomes resident after
           every gate_up block was dispatched, so the producers always run): the assumption CUB's decoupled
           look-back makes, true on every NVIDIA GPU in practice but not a documented guarantee. Removes the down
           launch and lets down blocks take SM slots as gate_up blocks drain (no kernel-boundary bubble). Opt-in.

Configs (gate_up phase; no autotune at serving time): M-bucket table FUSED_CONFIGS below. Per program the two weight
tiles together are 2*BLOCK_N rows, so BLOCK_N is half the unfused gate_up's (same rows per program, same grid size).
The down phase uses w8a16_gemv's own plan (config_for / CONFIGS) unchanged.
"""

from __future__ import annotations

import functools
import importlib.util
import sys
from pathlib import Path

try:
    import torch
    import torch.nn.functional as F
except Exception:  # noqa: BLE001
    torch = F = None

try:
    import triton
    import triton.language as tl
    TRITON_ERR = None
except Exception as _e:  # noqa: BLE001
    triton = tl = None
    TRITON_ERR = repr(_e)[:300]

HERE = Path(__file__).resolve().parent
K8_MODULE = "g4_w8a16_gemv"
OP_NAMESPACE, OP_NAME = "g4w8a16", "mlp"
MODES = ("two", "single")
SQRT_2_OVER_PI = 0.7978845608028654
N_SYNC = 2            # counters in front of the tile counters (single mode: done, exit)

# name -> (gemv|dot, BLOCK_M, BLOCK_N (intermediate columns; 2x weight rows), BLOCK_K, num_warps, num_stages)
FUSED_CONFIGS = {
    "gemv_m1": ("gemv", 1, 8, 256, 4, 1),
    "dot_m16": ("dot", 16, 16, 128, 4, 4),
    "dot_m32": ("dot", 32, 16, 128, 4, 4),
    "dot_m64": ("dot", 64, 32, 128, 4, 3),
}


def k8():
    """The w8a16_gemv module (already imported by the patch / bench under ``g4_w8a16_gemv``, else loaded from here)."""
    mod = sys.modules.get(K8_MODULE)
    if mod is None:
        spec = importlib.util.spec_from_file_location(K8_MODULE, HERE / "w8a16_gemv.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[K8_MODULE] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(K8_MODULE, None)
            raise
    return mod


def config_for(m: int) -> str:
    if m <= 1:
        return "gemv_m1"
    if m <= 16:
        return "dot_m16"
    if m <= 32:
        return "dot_m32"
    return "dot_m64"


def _block_k(bk: int, k: int) -> int:
    while bk > 16 and k % bk:
        bk //= 2
    if k % bk:
        raise ValueError(f"draft_mlp_fused: K={k} must be a multiple of 16")
    return bk


@functools.lru_cache(maxsize=4096)
def plan_gate_up(m: int, i: int, k: int, num_sms: int, cfg_name: str | None = None, allow_split: bool = True) -> dict:
    """Launch plan of the gate_up + GELU*up kernel for x [m, k] and an intermediate of i columns (weight [2i, k])."""
    K8 = k8()
    name = cfg_name or config_for(m)
    kind, bm, bn, bk0, warps, stages = FUSED_CONFIGS[name]
    bk = _block_k(bk0, k)
    n_tiles = -(-i // bn)
    m_tiles = max(1, -(-m // bm))
    nkb = k // bk
    split = 1
    if allow_split and m_tiles == 1 and m <= K8.SPLIT_MAX_M:
        want = -(-K8.TARGET_WAVES * num_sms // n_tiles)
        cap = max(1, min(K8.MAX_SPLIT, k // (K8.PARTIAL_DIV * max(m, 1)), nkb))
        split = max(1, min(want, cap))
    kbps = -(-nkb // split)
    split = -(-nkb // kbps)
    return {"config": name, "kind": kind, "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "num_warps": warps,
            "num_stages": stages, "split": split, "kb_per_split": kbps, "grid": (n_tiles, split, m_tiles),
            "ws_elems": 2 * split * m * i if split > 1 else 0, "tiles": n_tiles * m_tiles if split > 1 else 0}


@functools.lru_cache(maxsize=4096)
def plan(m: int, i: int, k: int, n: int, num_sms: int, mode: str = "two", cfg_name: str | None = None) -> dict:
    """Plan of one fused MLP call: x [m, k], gate_up [2i, k], down [n, i]. Pure function of its arguments."""
    if mode not in MODES:
        raise ValueError(f"draft_mlp_fused: unknown mode {mode!r}")
    K8 = k8()
    gu = plan_gate_up(m, i, k, num_sms, cfg_name, allow_split=mode == "two")
    dn = K8.plan(m, n, i, num_sms)
    out = {"mode": mode, "gate_up": gu, "down": dn}
    if mode == "single":
        if gu["grid"][2] != 1 or dn["grid"][2] != 1:
            raise ValueError(f"draft_mlp_fused: single mode needs one M tile (M={m})")
        p1 = gu["grid"][0]
        p2 = dn["grid"][0] * dn["split"]
        out.update({"P1": p1, "P2": p2, "grid": (p1 + p2,), "num_warps": gu["num_warps"],
                    "num_stages": gu["num_stages"], "ws_elems": dn["ws_elems"], "tiles": N_SYNC + dn["tiles"]})
    else:
        out.update({"ws_elems": gu["ws_elems"], "tiles": N_SYNC + gu["tiles"]})
    return out


def workspace_need(i: int, k: int, n: int, num_sms: int, max_m: int = 64, configs=None) -> tuple[int, int]:
    """(fp32 workspace elements, int32 counters) for both modes, M in 1..max_m (this module's own workspace; the
    two-launch down GEMV uses w8a16_gemv's)."""
    ws = cnt = 0
    for m in range(1, max_m + 1):
        for c in (configs or [None]):
            for mode in MODES:
                try:
                    p = plan(m, i, k, n, num_sms, mode, c)
                except ValueError:
                    continue
                ws, cnt = max(ws, p["ws_elems"]), max(cnt, p["tiles"])
    return ws, cnt


# --------------------------------------------------------------------------------------------------------- kernels
if triton is not None:
    @triton.jit
    def _gelu_tanh_mul(g, u):
        inner = 0.7978845608028654 * (g + 0.044715 * g * g * g)   # sqrt(2/pi); literal: jit globals must be constexpr
        return g * u / (1.0 + tl.exp(-2.0 * inner))   # g * sigmoid(2 inner) == 0.5 g (1 + tanh(inner))

    @triton.jit
    def _gu_tile(X, W, S, H, WS, CNT, M, I, K, stride_xm, SPLIT, KB_PER_SPLIT, pid_n, pid_k, pid_m, n_tiles,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, USE_DOT: tl.constexpr,
                 EVEN_N: tl.constexpr):
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < M
        n_mask = offs_n < I
        rk = tl.arange(0, BLOCK_K)
        kb0 = pid_k * KB_PER_SPLIT
        kb1 = tl.minimum(kb0 + KB_PER_SPLIT, K // BLOCK_K)
        kcol = (kb0 * BLOCK_K + rk)[None, :]
        x_ptrs = X + offs_m[:, None].to(tl.int64) * stride_xm + kcol
        wg_ptrs = W + offs_n[:, None].to(tl.int64) * K + kcol
        wu_ptrs = W + (offs_n + I)[:, None].to(tl.int64) * K + kcol
        if USE_DOT:
            acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for _ in range(kb0, kb1):
                x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
                if EVEN_N:
                    wg = tl.load(wg_ptrs)
                    wu = tl.load(wu_ptrs)
                else:
                    wg = tl.load(wg_ptrs, mask=n_mask[:, None], other=0.0)
                    wu = tl.load(wu_ptrs, mask=n_mask[:, None], other=0.0)
                acc_g = tl.dot(x, tl.trans(wg.to(x.dtype)), acc_g)       # e4m3 -> bf16/fp16 is exact
                acc_u = tl.dot(x, tl.trans(wu.to(x.dtype)), acc_u)
                x_ptrs += BLOCK_K
                wg_ptrs += BLOCK_K
                wu_ptrs += BLOCK_K
        else:
            g3 = tl.zeros((BLOCK_M, BLOCK_N, BLOCK_K), dtype=tl.float32)
            u3 = tl.zeros((BLOCK_M, BLOCK_N, BLOCK_K), dtype=tl.float32)
            for _ in range(kb0, kb1):
                x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
                if EVEN_N:
                    wg = tl.load(wg_ptrs).to(tl.float32)
                    wu = tl.load(wu_ptrs).to(tl.float32)
                else:
                    wg = tl.load(wg_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                    wu = tl.load(wu_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                g3 += x[:, None, :] * wg[None, :, :]
                u3 += x[:, None, :] * wu[None, :, :]
                x_ptrs += BLOCK_K
                wg_ptrs += BLOCK_K
                wu_ptrs += BLOCK_K
            acc_g = tl.sum(g3, axis=2)
            acc_u = tl.sum(u3, axis=2)
        sg = tl.load(S + offs_n, mask=n_mask, other=0.0)
        su = tl.load(S + I + offs_n, mask=n_mask, other=0.0)
        out_mask = m_mask[:, None] & n_mask[None, :]
        row = offs_m[:, None].to(tl.int64) * I + offs_n[None, :]
        if SPLIT == 1:
            h = _gelu_tanh_mul(acc_g * sg[None, :], acc_u * su[None, :])
            tl.store(H + row, h.to(H.dtype.element_ty), mask=out_mask)
        else:
            mi = M * I
            base = WS + pid_k.to(tl.int64) * 2 * mi
            tl.store(base + row, acc_g, mask=out_mask)
            tl.store(base + mi + row, acc_u, mask=out_mask)
            tl.debug_barrier()  # every thread's partials are stored before thread 0's release below
            tile = pid_m * n_tiles + pid_n
            prev = tl.atomic_add(CNT + tile, 1, sem="acq_rel", scope="gpu")
            if prev == SPLIT - 1:  # last split of this tile: fixed-order reduction, then the GELU*up epilogue
                tg = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                tu = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for j in range(0, SPLIT):
                    b = WS + j * 2 * mi
                    tg += tl.load(b + row, mask=out_mask, other=0.0, cache_modifier=".cg")
                    tu += tl.load(b + mi + row, mask=out_mask, other=0.0, cache_modifier=".cg")
                h = _gelu_tanh_mul(tg * sg[None, :], tu * su[None, :])
                tl.store(H + row, h.to(H.dtype.element_ty), mask=out_mask)
                tl.atomic_xchg(CNT + tile, 0)  # ready for the next launch / graph replay

    @triton.jit
    def _down_tile(X, W, S, Y, WS, CNT, M, N, K, stride_xm, SPLIT, KB_PER_SPLIT, pid_n, pid_k, pid_m, n_tiles,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, USE_DOT: tl.constexpr,
                   EVEN_N: tl.constexpr):
        # Same math and fix-up as w8a16_gemv._w8a16_kernel (kept in sync by the bench's fused-vs-unfused check).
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
                x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0, cache_modifier=".cg")
                if EVEN_N:
                    w = tl.load(w_ptrs)
                else:
                    w = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
                acc = tl.dot(x, tl.trans(w.to(x.dtype)), acc)
                x_ptrs += BLOCK_K
                w_ptrs += BLOCK_K
        else:
            acc3 = tl.zeros((BLOCK_M, BLOCK_N, BLOCK_K), dtype=tl.float32)
            for _ in range(kb0, kb1):
                x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0, cache_modifier=".cg").to(tl.float32)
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
            tl.debug_barrier()
            tile = pid_m * n_tiles + pid_n
            prev = tl.atomic_add(CNT + tile, 1, sem="acq_rel", scope="gpu")
            if prev == SPLIT - 1:
                tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for j in range(0, SPLIT):
                    tot += tl.load(WS + j * M * N + row, mask=out_mask, other=0.0, cache_modifier=".cg")
                tl.store(y_ptrs, (tot * s[None, :]).to(Y.dtype.element_ty), mask=out_mask)
                tl.atomic_xchg(CNT + tile, 0)

    @triton.jit(do_not_specialize=["M", "stride_xm", "SPLIT", "KB_PER_SPLIT"])
    def _gate_up_gelu_kernel(X, W, S, H, WS, CNT, M, I, K, stride_xm, SPLIT, KB_PER_SPLIT,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                             USE_DOT: tl.constexpr, EVEN_N: tl.constexpr):
        _gu_tile(X, W, S, H, WS, CNT, M, I, K, stride_xm, SPLIT, KB_PER_SPLIT, tl.program_id(0), tl.program_id(1),
                 tl.program_id(2), tl.num_programs(0), BLOCK_M, BLOCK_N, BLOCK_K, USE_DOT, EVEN_N)

    @triton.jit(do_not_specialize=["M", "stride_xm", "P1", "N2_TILES", "SPLIT2", "KBPS2"])
    def _mlp_single_kernel(X, WGU, SGU, H, WD, SD, Y, WS, CNT, M, I, K, N, stride_xm, P1, N2_TILES, SPLIT2, KBPS2,
                           BM1: tl.constexpr, BN1: tl.constexpr, BK1: tl.constexpr, DOT1: tl.constexpr,
                           EVEN1: tl.constexpr, BM2: tl.constexpr, BN2: tl.constexpr, BK2: tl.constexpr,
                           DOT2: tl.constexpr, EVEN2: tl.constexpr):
        pid = tl.program_id(0)
        zero = pid * 0
        if pid < P1:
            # producer: one gate_up tile (no split-K), h slice stored, then release on the done-counter CNT[0]
            _gu_tile(X, WGU, SGU, H, WS, CNT + 2, M, I, K, stride_xm, 1, K // BK1, pid, zero, zero, P1,
                     BM1, BN1, BK1, DOT1, EVEN1)
            tl.debug_barrier()
            tl.atomic_add(CNT, 1, sem="release", scope="gpu")
        else:
            q = pid - P1
            spins = 0
            while tl.load(CNT, volatile=True) < P1:   # resident only after every producer was dispatched
                spins += 1
            tl.atomic_add(CNT, 0, sem="acquire", scope="gpu")
            prev = tl.atomic_add(CNT + 1, 1, sem="acq_rel", scope="gpu")
            if prev == tl.num_programs(0) - P1 - 1:   # last consumer past the barrier: reset for the next launch
                tl.atomic_xchg(CNT + 1, 0)
                tl.atomic_xchg(CNT, 0)
            _down_tile(H, WD, SD, Y, WS, CNT + 2, M, N, I, I, SPLIT2, KBPS2, q % N2_TILES, q // N2_TILES, zero,
                       N2_TILES, BM2, BN2, BK2, DOT2, EVEN2)
else:
    _gate_up_gelu_kernel = _mlp_single_kernel = None


# ------------------------------------------------------------------------------------------------------ workspace
_WS: dict = {}       # device index -> (fp32 workspace, int32 counters)


def _dev_index(dev) -> int:
    dev = torch.device(dev)
    return dev.index if dev.index is not None else torch.cuda.current_device()


def ensure_workspace(device, i: int, k: int, n: int, configs=None) -> tuple[int, int]:
    """Allocate (or grow) this module's workspace + zeroed counters, and w8a16_gemv's for the down shape [n, i].
    Call before any CUDA graph capture. Returns this module's (workspace elements, counters)."""
    K8 = k8()
    idx = _dev_index(device)
    dev = torch.device("cuda", idx)
    K8.ensure_workspace(dev, [(n, i)])
    need_ws, need_cnt = workspace_need(i, k, n, K8.num_sms(idx), configs=configs)
    ws, cnt = _WS.get(idx, (None, None))
    if ws is None or ws.numel() < need_ws or cnt.numel() < need_cnt:
        ws_n = max(need_ws, 1, 0 if ws is None else ws.numel())
        cnt_n = max(need_cnt, 1, 0 if cnt is None else cnt.numel())
        _WS[idx] = (torch.empty(ws_n, dtype=torch.float32, device=dev),
                    torch.zeros(cnt_n, dtype=torch.int32, device=dev))
    return need_ws, need_cnt


def _check(x, qgu, sgu, qd, sd):
    M, K = x.shape
    if qgu.shape[1] != K or qgu.shape[0] % 2 or not qgu.is_contiguous() or sgu.numel() != qgu.shape[0]:
        raise ValueError(f"draft_mlp_fused: bad gate_up operands x{tuple(x.shape)} q{tuple(qgu.shape)}")
    i = qgu.shape[0] // 2
    if qd.shape[1] != i or not qd.is_contiguous() or sd.numel() != qd.shape[0]:
        raise ValueError(f"draft_mlp_fused: bad down operands q{tuple(qd.shape)} for I={i}")
    return M, K, i, qd.shape[0]


def _workspace(idx: int, p: dict):
    ws, cnt = _WS.get(idx, (None, None))
    if ws is None:
        raise RuntimeError("draft_mlp_fused: no workspace on this device; call ensure_workspace before the first launch")
    if ws.numel() < p["ws_elems"] or cnt.numel() < p["tiles"]:
        raise RuntimeError("draft_mlp_fused: workspace too small; call ensure_workspace with these shapes first")
    return ws, cnt


def launch_gate_up_gelu(x, qgu, sgu, cfg_name: str | None = None, out=None):
    """Kernel 1 of mode "two": h [M, I] = GELU_tanh(x Wg^T) * (x Wu^T) in x.dtype."""
    if _gate_up_gelu_kernel is None:
        raise RuntimeError(f"draft_mlp_fused: triton unavailable ({TRITON_ERR})")
    M, K = x.shape
    if qgu.shape[1] != K or qgu.shape[0] % 2 or not qgu.is_contiguous() or sgu.numel() != qgu.shape[0]:
        raise ValueError(f"draft_mlp_fused: bad gate_up operands x{tuple(x.shape)} q{tuple(qgu.shape)}")
    i = qgu.shape[0] // 2
    if x.stride(-1) != 1:
        x = x.contiguous()
    h = torch.empty((M, i), dtype=x.dtype, device=x.device) if out is None else out
    if M == 0:
        return h
    idx = _dev_index(x.device)
    p = plan_gate_up(M, i, K, k8().num_sms(idx), cfg_name)
    ws, cnt = _workspace(idx, {"ws_elems": p["ws_elems"], "tiles": N_SYNC + p["tiles"]})
    _gate_up_gelu_kernel[p["grid"]](x, qgu, sgu, h, ws, cnt[N_SYNC:], M, i, K, x.stride(0), p["split"],
                                    p["kb_per_split"], BLOCK_M=p["BLOCK_M"], BLOCK_N=p["BLOCK_N"],
                                    BLOCK_K=p["BLOCK_K"], USE_DOT=p["kind"] == "dot", EVEN_N=i % p["BLOCK_N"] == 0,
                                    num_warps=p["num_warps"], num_stages=p["num_stages"])
    return h


def launch_single(x, qgu, sgu, qd, sd, cfg_name: str | None = None):
    """Mode "single": the whole MLP in one launch (see the module docstring for the forward-progress assumption)."""
    if _mlp_single_kernel is None:
        raise RuntimeError(f"draft_mlp_fused: triton unavailable ({TRITON_ERR})")
    M, K, i, n = _check(x, qgu, sgu, qd, sd)
    if x.stride(-1) != 1:
        x = x.contiguous()
    y = torch.empty((M, n), dtype=x.dtype, device=x.device)
    if M == 0:
        return y
    h = torch.empty((M, i), dtype=x.dtype, device=x.device)
    idx = _dev_index(x.device)
    p = plan(M, i, K, n, k8().num_sms(idx), "single", cfg_name)
    ws, cnt = _workspace(idx, p)
    g, d = p["gate_up"], p["down"]
    _mlp_single_kernel[p["grid"]](x, qgu, sgu, h, qd, sd, y, ws, cnt, M, i, K, n, x.stride(0), p["P1"],
                                  d["grid"][0], d["split"], d["kb_per_split"],
                                  BM1=g["BLOCK_M"], BN1=g["BLOCK_N"], BK1=g["BLOCK_K"], DOT1=g["kind"] == "dot",
                                  EVEN1=i % g["BLOCK_N"] == 0, BM2=d["BLOCK_M"], BN2=d["BLOCK_N"], BK2=d["BLOCK_K"],
                                  DOT2=d["kind"] == "dot", EVEN2=n % d["BLOCK_N"] == 0,
                                  num_warps=p["num_warps"], num_stages=p["num_stages"])
    return y


def launch_mlp(x, qgu, sgu, qd, sd, mode: str = "two", cfg_name: str | None = None):
    """Fused MLP, y [M, n] in x.dtype. mode "two": gate_up+GELU*up kernel then the w8a16_gemv down launch."""
    if mode == "single":
        return launch_single(x, qgu, sgu, qd, sd, cfg_name)
    if mode != "two":
        raise ValueError(f"draft_mlp_fused: unknown mode {mode!r}")
    _check(x, qgu, sgu, qd, sd)
    return k8().launch(launch_gate_up_gelu(x, qgu, sgu, cfg_name), qd, sd)


# ------------------------------------------------------------------------------------------ unfused path / reference
_GELU_OP = []


def gelu_tanh_and_mul(gu):
    """[M, 2I] -> GELU_tanh(gu[:, :I]) * gu[:, I:], x.dtype out: vLLM's CUDA op when loaded (what the unfused draft
    runs), else the same math in torch (fp32 internally)."""
    if not _GELU_OP:
        op = None
        try:
            op = torch.ops._C.gelu_tanh_and_mul
        except (AttributeError, RuntimeError):
            op = None
        _GELU_OP.append(op)
    op = _GELU_OP[0]
    d = gu.shape[-1] // 2
    if op is not None and gu.is_cuda:
        out = torch.empty(gu.shape[:-1] + (d,), dtype=gu.dtype, device=gu.device)
        op(out, gu)
        return out
    return (F.gelu(gu[..., :d].float(), approximate="tanh") * gu[..., d:].float()).to(gu.dtype)


def unfused(x, qgu, sgu, qd, sd, wgu=None, wd=None):
    """The current three-launch sequence: W8A16 (or cuBLAS BF16 when BF16 weights are given) gate_up ->
    gelu_tanh_and_mul -> down."""
    if wgu is not None and wd is not None:
        return F.linear(gelu_tanh_and_mul(F.linear(x, wgu)), wd)
    K8 = k8()
    return K8.launch(gelu_tanh_and_mul(K8.launch(x, qgu, sgu)), qd, sd)


def reference(x, qgu, sgu, qd, sd, round_h: bool = False):
    """fp32 reference on the dequantized FP8 weights (no activation quant). round_h rounds the activated intermediate
    to x.dtype, as the fused kernel does (it is the down GEMV's BF16 operand). Returns fp32 [M, n]."""
    gu = x.float() @ (qgu.float() * sgu.reshape(-1, 1).float()).t()
    i = gu.shape[1] // 2
    h = F.gelu(gu[:, :i], approximate="tanh") * gu[:, i:]
    if round_h:
        h = h.to(x.dtype).float()
    return h @ (qd.float() * sd.reshape(-1, 1).float()).t()


# ------------------------------------------------------------------------------------------------------ custom op
def fake_mlp(x, qgu, sgu, qd, sd, wgu, wd, fused_max_m, w8a16_max_m, single):
    """Shape/dtype-only impl (FakeTensor / meta): [M, n] in x.dtype."""
    return x.new_empty((x.shape[0], qd.shape[0]))


def mlp_dispatch(x, qgu, sgu, qd, sd, wgu, wd, fused_max_m: int, w8a16_max_m: int, single: int):
    """Body of ``torch.ops.g4w8a16.mlp``. M <= fused_max_m: fused (mode "single" if single else "two"); otherwise the
    unfused sequence, on cuBLAS BF16 when M > w8a16_max_m > 0 and BF16 weights were kept (wgu/wd non-empty), else
    W8A16. Decided inside the opaque op, so torch.compile never branches on the batch size (as linear_hybrid)."""
    m = x.shape[0]
    if m <= fused_max_m:
        return launch_mlp(x, qgu, sgu, qd, sd, "single" if single else "two")
    if 0 < w8a16_max_m < m and wgu.numel() and wd.numel():
        return unfused(x, qgu, sgu, qd, sd, wgu, wd)
    return unfused(x, qgu, sgu, qd, sd)


_OP = None


def get_op():
    """``torch.ops.g4w8a16.mlp(x, qgu, sgu, qd, sd, wgu, wd, fused_max_m, w8a16_max_m, single)``; registered once per
    process. wgu / wd: the kept BF16 weights, or empty tensors when none are kept."""
    global _OP
    if _OP is not None:
        return _OP
    ns = getattr(torch.ops, OP_NAMESPACE)
    if hasattr(ns, OP_NAME):
        _OP = getattr(ns, OP_NAME)
        return _OP

    @torch.library.custom_op(f"{OP_NAMESPACE}::{OP_NAME}", mutates_args=())
    def _mlp(x: torch.Tensor, qgu: torch.Tensor, sgu: torch.Tensor, qd: torch.Tensor, sd: torch.Tensor,
             wgu: torch.Tensor, wd: torch.Tensor, fused_max_m: int, w8a16_max_m: int, single: int) -> torch.Tensor:
        return mlp_dispatch(x, qgu, sgu, qd, sd, wgu, wd, fused_max_m, w8a16_max_m, single)

    _mlp.register_fake(fake_mlp)
    _OP = getattr(ns, OP_NAME)
    return _OP
