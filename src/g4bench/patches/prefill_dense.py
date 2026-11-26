"""Runtime ``prefill_dense`` (no text edit of its own): the target's prefill-sized qkv / o / down linears on the dense
CuTe sm_120 GEMM (kernels/cute_gemm/dense_gemm_pp.py) instead of cuBLAS. Loaded by the ``fused_mlp`` runtime
(src/g4bench/patches/fused_mlp.py) when ``G4_FUSED_MLP=1`` AND ``G4_PREFILL_DENSE=1``; unset, nothing here is imported.

Hook: ``fused_mlp.attach`` (run in every target ``Gemma4MLP.__init__``, i.e. while the model is BUILT, before its
weights load) calls ``install(type(gate_up_proj.quant_method))`` once. That wraps the class method
``UnquantizedLinearMethod.process_weights_after_loading``: after upstream's body, ``maybe_attach(method, layer)``
replaces ``method._gemm_impl`` of that one layer (every linear has its own ``UnquantizedLinearMethod`` instance,
vLLM v0.33.0 linear.py 170-176 / 292) by a function calling the opaque custom op ``torch.ops.g4pdg.linear(x, w)``,
only when: the layer is a target layer (``layer.prefix`` without ``draft_model`` / ``vision`` / ``audio``), it is
not the fused gate_up (``_g4_fmlp_target``), it has no bias, its weight is a 2-D contiguous BF16 CUDA tensor with
K % 64 == 0 and N % 128 == 0, and ``_gemm_impl`` is ``default_unquantized_gemm`` (= ``F.linear``). ``apply`` itself is
untouched; dynamo traces it (after loading) and sees a plain function calling a custom op (same plumbing as
``prefill_gemm_tune``, D-102). The first layer of each (N, K) shape is checked on its real weight against
``F.linear`` (every tile, several M; raises on mismatch: no silent fallback).

Measured (kernels/prefill_dense_check.py, results/kernels/20261126T154341Z-prefill_dense_check-7ef263): outputs are
bit-identical to cuBLAS 13.10 at every checked (shape, M) (28 M values, 819-8704), so greedy trajectories should not
move; with G4_FUSED_MLP_MT the linears of one forward take 1.0-1.1 % less at 819-896 rows, 3.7-4.7 % less at
897-1024, 2-3.3 % at 1100-2048 (except ~0 at 1640), 0-1.3 % at 6553-8704.

The op (fake impl -> empty [*, N]) is opaque to torch.compile; the M-dependent choice happens in eager Python:
M = rows of x; M >= ``G4_PREFILL_DENSE_MIN_M`` (default 768) and a tile in ``TILE_TABLE`` for (N, K, M) -> the CuTe
kernel; else ``F.linear(x, w)`` exactly as upstream (decode / verify / CUDA-graph sizes). Outputs come from
``torch.empty``; no host sync. Numerics: fp32 accumulation in k order, one RN rounding to BF16 - the same class as
cuBLAS; bit-identical to cuBLAS 13.10 wherever measured (its kernels at these shapes do not split K), which is
not guaranteed for shapes / M the check did not cover.
"""

from __future__ import annotations

import logging
import os
import pathlib

NAME = "prefill_dense"
ENV = "G4_PREFILL_DENSE"
ENV_MIN_M = "G4_PREFILL_DENSE_MIN_M"
ENV_TILE = "G4_PREFILL_DENSE_TILE"   # force one tile label for every supported shape (bench / debugging)
ENV_MAX_M = "G4_PREFILL_DENSE_MAX_M"  # above this many rows cuBLAS runs (8K steps: D-163)
ENVS = (ENV, ENV_MIN_M, ENV_MAX_M, ENV_TILE)
DEFAULT_MIN_M = 768
DEFAULT_MAX_M = 3072
SKIP_PARTS = ("draft", "vision", "audio", "embed")  # substrings: vision_tower, embed_vision, embedding_projection, ...
OP_NAMESPACE = "g4pdg"
OP_NAME = "linear"
KERNEL_REL = "kernels/cute_gemm/dense_gemm_pp.py"
# label -> constructor kwargs of Sm120DenseGemmPPKernel
TILES = {
    "d_t128x128x64_a2x4": dict(tile_shape_mnk=(128, 128, 64), atom_layout=(2, 4, 1)),
    "d_t256x128x64": dict(tile_shape_mnk=(256, 128, 64)),
    "d_t128x256x64_a2x4": dict(tile_shape_mnk=(128, 256, 64), atom_layout=(2, 4, 1)),
}
# (N, K) -> (M_lo, M_hi, label) rows, first match wins; no match = cuBLAS. Per 128-row bucket (our kernels' time is
# flat inside one), a tile is listed where it beat cuBLAS 13.10 by >= 1.5 % at BOTH sampled rows of the bucket
# (M = 128j - 64 and 128j) and was bit-identical to it: kernels/dense_gemm_pp_bench.py sweeps
# results/kernels/20261126T153337Z-dense_gemm_pp_bench-471e95 (768-2304 step 64, 2560-8704 step 512) and
# 20261126T153725Z-dense_gemm_pp_bench-f70705 (2368-3072 and 6400-8704 step 64). 3073-6400 is not swept (cuBLAS).
# Sliding qkv 1665-1792 (1.023 in the sweep) was dropped: 0.998 at M = 1712 in kernels/prefill_dense_check.py.
_A, _W, _T = "d_t128x128x64_a2x4", "d_t256x128x64", "d_t128x256x64_a2x4"
TILE_TABLE: dict[tuple[int, int], list[tuple[int, int, str | None]]] = {
    (8192, 3840): [(897, 1024, _A), (1281, 1408, _T), (1921, 2176, _T), (2689, 2944, _T),
                   (2945, 3072, _A), (6657, 6912, _A), (7425, 7552, _A)],                     # sliding qkv
    (8704, 3840): [(897, 1024, _A), (1281, 1408, _T), (1537, 1664, _A), (1921, 2048, _T), (2305, 2432, _A),
                   (2433, 2816, _T), (2817, 3072, _A), (6401, 6528, _A), (7681, 7808, _W)],   # global qkv
    (3840, 4096): [(2945, 3072, _W), (7169, 7424, _W), (7425, 7552, _T), (7553, 7808, _W),
                   (7937, 8704, _A)],                                                         # sliding o
    (3840, 8192): [(2945, 3072, _W), (7937, 8064, _A)],                                       # global o
    (3840, 15360): [(2561, 2816, _W), (2817, 2944, _T), (2945, 3072, _W), (7553, 7808, _W),
                    (7937, 8064, _A)],                                                        # down
}
CHECK_M = (777, 1024, 3100)
CHECK_TOL = 0.02          # max |cute - F.linear| <= tol * max |F.linear| (bf16 output, ~1 ulp)
RUNTIME_PATH = str(pathlib.Path(__file__).resolve())

torch = F = None
if __name__ != "g4patch_" + NAME:
    try:
        import torch
        import torch.nn.functional as F
    except Exception:  # noqa: BLE001
        torch = F = None

logger = logging.getLogger("vllm.g4patch." + NAME)


def enabled(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    return (environ.get(ENV) or "").strip() == "1"


_MIN_M: int | None = None


def min_m() -> int:
    global _MIN_M
    if _MIN_M is None:
        try:
            _MIN_M = max(1, int(os.environ.get(ENV_MIN_M, "") or DEFAULT_MIN_M))
        except ValueError:
            _MIN_M = DEFAULT_MIN_M
    return _MIN_M


_MAX_M: int | None = None


def max_m() -> int:
    global _MAX_M
    if _MAX_M is None:
        try:
            _MAX_M = max(1, int(os.environ.get(ENV_MAX_M, "") or DEFAULT_MAX_M))
        except ValueError:
            _MAX_M = DEFAULT_MAX_M
    return _MAX_M


def supported(n: int, k: int, label: str) -> bool:
    bm, bn, bk = TILES[label]["tile_shape_mnk"]
    return n % bn == 0 and k % bk == 0


def choose(n: int, k: int, m: int) -> str | None:
    """Tile label for an (N, K) linear at M rows, or None (cuBLAS)."""
    if m < min_m() or m > max_m():
        return None
    forced = os.environ.get(ENV_TILE, "").strip()
    if forced:
        if forced not in TILES:
            raise ValueError(f"{ENV_TILE}={forced!r}; known: {', '.join(TILES)}")
        return forced if supported(n, k, forced) else None
    for lo, hi, label in TILE_TABLE.get((n, k), ()):
        if lo <= m <= hi:
            return label if label is None or supported(n, k, label) else None
    return None


def target_prefix(prefix: str) -> bool:
    parts = str(prefix or "").split(".")
    return bool(prefix) and "layers" in parts and not any(s in str(prefix) for s in SKIP_PARTS)


class _Cute:
    def __init__(self):
        import contextlib
        import importlib.util
        import io
        import sys

        here = pathlib.Path(__file__).resolve()
        path = next((c for c in [pathlib.Path("/repo/" + KERNEL_REL)] + [d / KERNEL_REL for d in here.parents]
                     if c.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"{KERNEL_REL} not found (looked in /repo and next to this runtime)")
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack

        mname = "g4_dense_gemm_pp"
        mod = sys.modules.get(mname)
        if mod is None:
            spec = importlib.util.spec_from_file_location(mname, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mname] = mod
            spec.loader.exec_module(mod)
        self.cuda, self.from_dlpack = cuda, from_dlpack
        try:
            max_active = cutlass.utils.HardwareInfo().get_max_active_clusters(1)
        except Exception:  # noqa: BLE001
            max_active = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        dev = torch.device("cuda", torch.cuda.current_device())
        xs = torch.empty(256, 4096, device=dev, dtype=torch.bfloat16)
        ws = torch.empty(3840, 4096, device=dev, dtype=torch.bfloat16)
        cs = torch.empty(256, 3840, device=dev, dtype=torch.bfloat16)
        stream = self.stream()
        self.fns = {}
        for label, kw in TILES.items():
            kern = mod.Sm120DenseGemmPPKernel(cutlass.Float32, **kw)
            with contextlib.redirect_stdout(io.StringIO()):
                self.fns[label] = cute.compile(kern, self.ct(xs), self.ct(ws), self.ct(cs), max_active, stream)
        self._w_ct = {}

    def stream(self):
        return self.cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def ct(self, t):
        rows, cols = t.shape
        return self.from_dlpack(t.as_strided((rows, cols, 1), (t.stride(0), 1, rows * t.stride(0))),
                                assumed_align=16).mark_layout_dynamic(leading_dim=1)

    def run(self, x2, w, out, label):
        key = (w.data_ptr(), tuple(w.shape))
        wct = self._w_ct.get(key)
        if wct is None:
            wct = self._w_ct[key] = self.ct(w)
        self.fns[label](self.ct(x2), wct, self.ct(out), self.stream())
        return out


_CUTE: _Cute | None = None
_OP = None
_CHECKED: dict = {}
_ATTACHED: list = []
_INSTALLED: set = set()


def linear_impl(x, w):
    k = x.shape[-1]
    n = w.shape[0]
    x2 = x.reshape(-1, k)
    m = x2.shape[0]
    label = choose(n, k, m) if _CUTE is not None else None
    if label is None:
        return F.linear(x, w)
    if not x2.is_contiguous() or x2.data_ptr() % 16:
        x2 = x2.contiguous()
    out = torch.empty(m, n, device=x.device, dtype=x.dtype)
    _CUTE.run(x2, w, out, label)
    return out.view(*x.shape[:-1], n)


def fake_linear(x, w):
    return x.new_empty(*x.shape[:-1], w.shape[0])


def get_op():
    global _OP
    if _OP is not None:
        return _OP
    ns = getattr(torch.ops, OP_NAMESPACE)
    if hasattr(ns, OP_NAME):
        _OP = getattr(ns, OP_NAME)
        return _OP

    @torch.library.custom_op(f"{OP_NAMESPACE}::{OP_NAME}", mutates_args=(), schema="(Tensor x, Tensor w) -> Tensor")
    def _op(x, w):
        return linear_impl(x, w)

    _op.register_fake(fake_linear)
    _OP = getattr(ns, OP_NAME)
    return _OP


def check(w) -> dict:
    """Every tile that supports this (N, K), at CHECK_M rows, on the real weight vs F.linear; raises on mismatch."""
    n, k = w.shape
    gen = torch.Generator(device=w.device).manual_seed(0)
    worst = {}
    for m in CHECK_M:
        x = torch.randn(m, k, device=w.device, dtype=w.dtype, generator=gen)
        ref = F.linear(x, w).float()
        scale = max(float(ref.abs().max()), 1e-6)
        for label in TILES:
            if not supported(n, k, label):
                continue
            got = _CUTE.run(x, w, torch.full((m, n), float("nan"), device=w.device, dtype=w.dtype), label)
            err = float((got.float() - ref).abs().max()) / scale
            worst[f"{label}@{m}"] = round(err, 5)
            if not err <= CHECK_TOL:   # also catches NaN (unwritten rows / tiles)
                raise RuntimeError(f"{NAME}: {label} at (N, K, M) = ({n}, {k}, {m}): rel err {err:.4g} > {CHECK_TOL}")
    torch.cuda.synchronize()
    return worst


def maybe_attach(method, layer) -> bool:
    """Route this linear's GEMM through the op (target BF16 qkv / o / down layers only)."""
    global _CUTE
    if getattr(layer, "_g4_fmlp_target", False) or getattr(layer, "_g4_pdg", False):
        return False
    if not target_prefix(getattr(layer, "prefix", "")) or getattr(layer, "bias", None) is not None:
        return False
    w = getattr(layer, "weight", None)
    if w is None or w.dim() != 2 or w.dtype != torch.bfloat16 or not w.is_cuda or not w.is_contiguous():
        return False
    n, k = w.shape
    if k % 64 or n % 128:
        return False
    impl = getattr(method, "_gemm_impl", None)
    if getattr(impl, "__name__", "") != "default_unquantized_gemm":
        return False
    if torch.cuda.get_device_capability(w.device) != (12, 0):
        return False
    if _CUTE is None:
        _CUTE = _Cute()
    if (n, k) not in _CHECKED:
        _CHECKED[(n, k)] = check(w.data)
        logger.info("%s: (N, K) = (%d, %d) load check %s; table %s", NAME, n, k, _CHECKED[(n, k)],
                    TILE_TABLE.get((n, k)))
    op = get_op()

    def _g4_pdg_gemm(layer, x, weight, bias=None):
        if bias is not None:
            return F.linear(x, weight, bias)
        return op(x, weight)

    method._gemm_impl = _g4_pdg_gemm
    layer._g4_pdg = True
    _ATTACHED.append(str(layer.prefix))
    if len(_ATTACHED) in (1, 96, 144):
        logger.info("%s: %d linear(s) attached (latest %s, min M %d)", NAME, len(_ATTACHED), layer.prefix, min_m())
    return True


def install(method_cls) -> bool:
    """Wrap ``method_cls.process_weights_after_loading`` once (class level, before any weight loads)."""
    if method_cls in _INSTALLED or torch is None or not torch.cuda.is_available():
        return False
    orig = method_cls.process_weights_after_loading

    def process_weights_after_loading(self, layer, _orig=orig):
        _orig(self, layer)
        maybe_attach(self, layer)

    method_cls.process_weights_after_loading = process_weights_after_loading
    _INSTALLED.add(method_cls)
    logger.info("%s: installed on %s.process_weights_after_loading", NAME, method_cls.__name__)
    return True
