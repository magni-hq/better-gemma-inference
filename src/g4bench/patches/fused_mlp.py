"""Image patch ``fused_mlp``: Gemma 4 target MLP gate_up GEMM + GELU_tanh*mul as ONE fused kernel at prefill sizes.

Target: ``vllm/model_executor/models/gemma4.py`` of the pinned image (vLLM v0.33.0), class ``Gemma4MLP`` (256-286):
``gate_up, _ = self.gate_up_proj(x); x = self.act_fn(gate_up); x, _ = self.down_proj(x)`` with
``MergedColumnParallelLinear([I] * 2)`` (weight [2I, H], gate rows then up rows) and
``get_act_and_mul_fn("gelu_pytorch_tanh")`` = ``GeluAndMul(approximate="tanh")``. Like the other runtime patches this
file is ALSO the runtime: ``patch_text`` embeds its absolute path (``/opt/g4patches/fused_mlp.py`` in the image) and the
patched module loads it by path, only when ``G4_FUSED_MLP=1``.

Why (D-136): at prefill (1K x 1 profile, M = 858) gate_up is a cuBLAS GEMM writing [M, 30720] BF16 (524 us/layer) and
Inductor's ``triton_poi_fused_gelu_mul_slice`` reads it back (31 us/layer, ~10x more at 8K). The CuTe DSL sm_120 kernel
``kernels/cute_gemm/fused_gemm.py`` (TMA + mma.sync, persistent, warp-specialised; gate/up weight rows interleaved
once at load) computes GELU_tanh(gate) * up in its epilogue and writes only [M, 15360]: bench
(``kernels/fused_mlp_bench.py``) 1.01x / 1.07x / 1.06x / 1.06x / 1.08x of cuBLAS 13.10 + gelu_mul at M = 858 / 1024 /
2048 / 4096 / 8192, 0.96x at 512 (hence the M threshold).

Edits (marker ``# g4bench:fused_mlp``):
  1. helper ``_g4_fmlp()`` before ``class Gemma4MLP``: None unless G4_FUSED_MLP=1 (read once per process), otherwise
     this module loaded by path.
  2. end of ``Gemma4MLP.__init__``: ``self._g4_fmlp = _g4_fmlp().attach(self, prefix, quant_config,
     hidden_activation)`` when enabled, else False. ``attach`` accepts only target layers (prefix without
     ``draft_model`` / ``vision`` / ``audio``), no quant_config, ``gelu_pytorch_tanh``, CUDA sm_120. For an accepted
     layer it wraps that gate_up linear's ``quant_method.process_weights_after_loading`` so that, right after the
     checkpoint is loaded (outside any trace), the weight is permuted IN PLACE to interleaved rows (row 2j = gate j,
     2j+1 = up j; same memory, no extra copy kept). The first layer also compiles the kernels and checks them on its
     real weight against the unfused reference (raises on mismatch: no silent fallback).
  3. ``Gemma4MLP.forward``: if ``self._g4_fmlp``: ``x = torch.ops.g4fmlp.gate_up_act(x, self.gate_up_proj.weight)``
     then ``down_proj`` as upstream. ``_g4_fmlp`` is a plain bool module attribute (constant to dynamo).
Unset env: ``_g4_fmlp`` is False everywhere, the forward is upstream's; nothing is imported.

The op ``torch.ops.g4fmlp.gate_up_act(x, w_interleaved) -> [M, I]`` (fake impl -> empty) is opaque to torch.compile, so
the M-dependent choice happens in eager Python inside it (no symbolic-shape guards, no recompiles). M = rows of x:
  * M >= ``G4_FUSED_MLP_MIN_M`` (default 768): the fused CuTe kernel (tile 128x128x64 below M = 3072, 128x256x64 from
    3072; ``G4_FUSED_MLP_TILE`` forces one). With ``G4_FUSED_MLP_PP=1`` the rows >= 3072 instead run the epilogue-tuned
    ``Sm120FusedMlpPPKernel`` (kernels/cute_gemm/fused_gemm_pp.py: 64x64 warp tiles, split k-tile boundary, 16 B
    stores, branch-free exact division; bit-identical outputs; kernels/fused_mlp_pp_bench.py: 1.025-1.029x the
    128x256x64 kernel at M = 4096 / 8704, 1.024x at 7234): tile 256x128x64 when ceil(M/256)*256 == ceil(M/128)*128
    (no extra tail rows), else 128x256x64 with a 2x4 warp layout (the 256-row tile loses its gain to the M tail, e.g.
    7234 rows). Unset: today's kernels only (the PP module is not even loaded).
  * ``G4_FUSED_MLP_MT=1`` (default unset): below 3072 rows the tile comes from ``MT_TABLE`` (row ranges measured by
    kernels/dense_gemm_pp_bench.py: e.g. 128x192x64 near 1K rows, where 128x128 tiles leave a partial 11th wave);
    every label computes each output with the same k-order and epilogue (bit-identical to the 128x128 kernel).
  * ``G4_PREFILL_DENSE=1`` (default unset): ``attach`` also installs the ``prefill_dense`` runtime (next to this file)
    on the target's other BF16 linears (qkv / o / down): at prefill sizes they run the dense CuTe GEMM
    (kernels/cute_gemm/dense_gemm_pp.py) instead of cuBLAS; see prefill_dense.py. Unset: not imported.
  * lo <= M <= hi with ``G4_FUSED_MLP_SMALL=lo-hi`` (default unset): the fused kernel on a 64x128x64 tile (spec-decode
    verify sizes, e.g. 16 requests x 11 rows = 176; kernels/cute_gemm/verify_bench.py).
  * else (decode / verify / CUDA-graph capture sizes): cuBLAS ``F.linear(x, w_interleaved)`` -> [M, 2I] interleaved,
    then a Triton GELU_tanh*mul over adjacent pairs, written like Inductor's kernel (fp32 math from the BF16 values,
    tanh form, one rounding): same launches as upstream (GEMM + one elementwise kernel), same math up to fp32 ulps.
No host sync, no data-dependent control flow beyond M, outputs allocated with torch.empty (graph pool under capture),
both kernel families compiled at load (before CUDA-graph capture). Lossless class: same BF16 operands, fp32
accumulation; the fused path skips the BF16 rounding of the GEMM output only if ``G4_FUSED_MLP_ROUND=0`` (default
rounds gate/up to BF16 before the activation, like the unfused path).

Requires VLLM_DISABLE_COMPILE_CACHE=1 (the lead sets it): the AOT compile cache key does not see the env gate.
Not supported: weight reload / RL weight sync (the interleave runs once at load), tensor parallel > 1 untested.
"""

from __future__ import annotations

import logging
import os
import pathlib

NAME = "fused_mlp"
MODULE = "vllm"
RELPATH = "model_executor/models/gemma4.py"
MARKER = "# g4bench:fused_mlp"
ENV = "G4_FUSED_MLP"
ENV_MIN_M = "G4_FUSED_MLP_MIN_M"
ENV_TILE = "G4_FUSED_MLP_TILE"
ENV_ROUND = "G4_FUSED_MLP_ROUND"
ENV_SMALL = "G4_FUSED_MLP_SMALL"
ENV_PP = "G4_FUSED_MLP_PP"
ENV_MT = "G4_FUSED_MLP_MT"   # M-dependent tile table below BIG_TILE_M rows (MT_TABLE)
ENV_DENSE = "G4_PREFILL_DENSE"   # prefill_dense.py: qkv / o / down on the dense CuTe GEMM at prefill sizes
ENVS = (ENV, ENV_MIN_M, ENV_TILE, ENV_ROUND, ENV_SMALL, ENV_PP, ENV_MT, ENV_DENSE)
DEFAULT_MIN_M = 768
BIG_TILE_M = 3072
TILES = {"t128x128x64": (128, 128, 64), "t128x256x64": (128, 256, 64)}
SMALL_TILE = "t64x128x64"   # verify-size band (G4_FUSED_MLP_SMALL); compiled only when the band is set
SMALL_TILES = {SMALL_TILE: (64, 128, 64)}
# G4_FUSED_MLP_MT: extra served-class tile, compiled only with the flag; and the table of (lo, hi, label) row ranges
# below BIG_TILE_M (first match wins; no match -> tile_for's default). Labels: TILES, MT_TILES or PP_TILES (all the
# same per-element k-order and epilogue math: bit-identical outputs). From kernels/dense_gemm_pp_bench.py.
MT_TILES = {"t128x192x64": (128, 192, 64)}
# Per 128-row bucket where a tile beat the 128x128 kernel by >= 1.5 % at both sampled rows (M = 128j - 64, 128j):
# results/kernels/20261126T153337Z-dense_gemm_pp_bench-471e95 and 20261126T153725Z-dense_gemm_pp_bench-f70705.
MT_TABLE: tuple[tuple[int, int, str], ...] = (
    (769, 1024, "t128x192x64"), (1025, 1152, "pp_t128x256x64_a2x4"), (1281, 1408, "t128x192x64"),
    (1409, 1536, "pp_t128x256x64_a2x4"), (1665, 1920, "pp_t128x256x64_a2x4"), (1921, 2048, "t128x192x64"),
    (2049, 2304, "pp_t128x256x64_a2x4"), (2433, 2560, "pp_t256x128x64"), (2561, 2816, "t128x192x64"),
    (2817, 2944, "pp_t128x256x64_a2x4"))
SKIP_PARTS = ("draft_model", "vision", "audio")
OP_NAMESPACE = "g4fmlp"
OP_NAME = "gate_up_act"
KERNEL_REL = "kernels/cute_gemm/fused_gemm.py"
KERNEL_REMOTE = "/repo/" + KERNEL_REL   # modal_app.REPO_REMOTE: the repo is mounted in every container
# G4_FUSED_MLP_PP: prefill-size (>= BIG_TILE_M rows) kernels from the epilogue-tuned file next to fused_gemm.py
KERNEL_PP_REL = "kernels/cute_gemm/fused_gemm_pp.py"
_PP_KNOBS = {"vec_store": "ptr", "fast_div": True, "batch_epi": True}   # no cluster (cluster_n=2 is disabled there)
PP_TILES = {
    "pp_t256x128x64": dict(tile_shape_mnk=(256, 128, 64), **_PP_KNOBS),
    "pp_t128x256x64_a2x4": dict(tile_shape_mnk=(128, 256, 64), atom_layout=(2, 4, 1), **_PP_KNOBS),
}
CHECK_M = (1, 300, 777, 1024, 3100)     # load-time check: both paths, both tiles, M tails
CHECK_TOL = 0.02                        # max |fused - unfused| <= tol * max |unfused| (bf16 output, ~1 ulp)
RUNTIME_PATH = str(pathlib.Path(__file__).resolve())

HELPER_TEMPLATE = """\


{marker} (g4inference-optimization-lab image patch): when {env}=1 the target
# MLP's gate_up GEMM + GELU_tanh*mul run as one fused kernel at prefill sizes. Unset: upstream.
_G4_FMLP_RUNTIME = {runtime!r}
_G4_FMLP_MOD = None


def _g4_fmlp():
    # The runtime module, or None unless {env}=1 (read once per process; nothing imported).
    global _G4_FMLP_MOD
    if _G4_FMLP_MOD is None:
        import os

        if os.environ.get("{env}", "").strip() != "1":
            _G4_FMLP_MOD = False
        else:
            import importlib.util
            import sys

            name = "g4patch_runtime_{name}"
            mod = sys.modules.get(name)
            if mod is None:
                spec = importlib.util.spec_from_file_location(name, _G4_FMLP_RUNTIME)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[name] = mod
                spec.loader.exec_module(mod)
            _G4_FMLP_MOD = mod
    return _G4_FMLP_MOD or None
"""

CLASS_ANCHOR = "\n\nclass Gemma4MLP(nn.Module):\n"

BODY_ANCHOR = """\
        self.act_fn = get_act_and_mul_fn(hidden_activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x
"""
BODY_NEW = f"""\
        self.act_fn = get_act_and_mul_fn(hidden_activation)
        self._g4_fmlp = False  {MARKER}
        if _g4_fmlp() is not None:
            self._g4_fmlp = _g4_fmlp().attach(self, prefix, quant_config, hidden_activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._g4_fmlp:  {MARKER}
            x = torch.ops.{OP_NAMESPACE}.{OP_NAME}(x, self.gate_up_proj.weight)
            x, _ = self.down_proj(x)
            return x
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x
"""


def edits(runtime_path: str = RUNTIME_PATH) -> tuple[tuple[str, str], ...]:
    """(anchor, replacement) pairs; anchors occur exactly once in the unpatched file and replacements keep them."""
    helper = HELPER_TEMPLATE.format(marker=MARKER, env=ENV, runtime=runtime_path, name=NAME)
    return ((CLASS_ANCHOR, helper + CLASS_ANCHOR), (BODY_ANCHOR, BODY_NEW))


class PatchError(RuntimeError):
    pass


def patch_text(src: str, runtime_path: str = RUNTIME_PATH) -> tuple[str, bool]:
    """Return (patched source, changed). Idempotent; raises PatchError on any anchor mismatch."""
    eds = edits(runtime_path)
    if MARKER in src:
        for _, new in eds:
            if src.count(new) != 1:
                raise PatchError(f"{NAME}: file carries the marker but a patched block is missing or duplicated")
        return src, False
    out = src
    for anchor, new in eds:
        n = out.count(anchor)
        if n != 1:
            raise PatchError(f"{NAME}: anchor found {n} times (expected exactly 1):\n{anchor}")
        out = out.replace(anchor, new, 1)
    return out, True


# ------------------------------------------------------------------------------------------------------ runtime
# apply.py loads this file as ``g4patch_<NAME>`` during the image build and only needs patch_text: skip torch there.
torch = F = triton = tl = None
if __name__ != "g4patch_" + NAME:
    try:
        import torch
        import torch.nn.functional as F
    except Exception:  # noqa: BLE001
        torch = F = None
    try:
        import triton
        import triton.language as tl
    except Exception:  # noqa: BLE001
        triton = tl = None

logger = logging.getLogger("vllm.g4patch." + NAME)


_MIN_M: int | None = None


def min_m() -> int:
    global _MIN_M
    if _MIN_M is None:
        try:
            _MIN_M = max(1, int(os.environ.get(ENV_MIN_M, "") or DEFAULT_MIN_M))
        except ValueError:
            _MIN_M = DEFAULT_MIN_M
    return _MIN_M


_PP: bool | None = None


def pp_enabled() -> bool:
    """G4_FUSED_MLP_PP=1 (read once per process): rows >= BIG_TILE_M take the PP kernel (default off)."""
    global _PP
    if _PP is None:
        _PP = os.environ.get(ENV_PP, "").strip() == "1"
    return _PP


_MT: bool | None = None


def mt_enabled() -> bool:
    """G4_FUSED_MLP_MT=1 (read once per process): rows below BIG_TILE_M take MT_TABLE's tile (default off)."""
    global _MT
    if _MT is None:
        _MT = os.environ.get(ENV_MT, "").strip() == "1"
    return _MT


def mt_tile_for(m: int) -> str | None:
    for lo, hi, label in MT_TABLE:
        if lo <= m <= hi:
            return label
    return None


def pp_tile_for(m: int) -> str:
    """256x128x64 unless 256-row tiles add M-tail rows that 128-row tiles do not (then 128x256x64, warps 2x4)."""
    return "pp_t256x128x64" if -(-m // 256) * 256 == -(-m // 128) * 128 else "pp_t128x256x64_a2x4"


def tile_for(m: int) -> str:
    forced = os.environ.get(ENV_TILE, "").strip()
    if forced:
        if forced not in TILES:
            raise ValueError(f"{ENV_TILE}={forced!r}; known: {', '.join(TILES)}")
        return forced
    if m >= BIG_TILE_M:
        return pp_tile_for(m) if pp_enabled() else "t128x256x64"
    if mt_enabled():
        return mt_tile_for(m) or "t128x128x64"
    return "t128x128x64"


_SMALL: tuple[int, int] | None | bool = False


def small_band() -> tuple[int, int] | None:
    """G4_FUSED_MLP_SMALL="lo-hi": rows lo <= M <= hi also take the fused kernel, on the 64x128x64 tile (verify sizes;
    kernels/cute_gemm/verify_bench.py: 1.09x of cuBLAS + GELU*mul at M = 80 / 176, 1.15x at 128, a loss from 256 rows,
    where 64-row tiles need a 5th wave). Unset / malformed: None (no band; the lead's behaviour)."""
    global _SMALL
    if _SMALL is False:
        _SMALL = None
        raw = os.environ.get(ENV_SMALL, "").strip()
        if raw:
            try:
                lo, hi = (int(v) for v in raw.split("-", 1))
                if 1 <= lo <= hi:
                    _SMALL = (lo, hi)
            except ValueError:
                pass
            if _SMALL is None:
                logger.warning("%s: ignoring %s=%r (want lo-hi)", NAME, ENV_SMALL, raw)
    return _SMALL


def in_small_band(m: int) -> bool:
    band = small_band()
    return band is not None and band[0] <= m <= band[1]


def round_inputs() -> bool:
    return os.environ.get(ENV_ROUND, "1").strip().lower() not in ("0", "false", "off", "no")


def target_layer(prefix: str, quant_config, hidden_activation: str) -> bool:
    if quant_config is not None or hidden_activation != "gelu_pytorch_tanh":
        return False
    parts = str(prefix or "").split(".")
    return not any(p in parts for p in SKIP_PARTS)


def interleave_(w) -> None:
    """In place: [2I, K] gate rows then up rows -> row 2j = gate j, row 2j+1 = up j."""
    two_i, k = w.shape
    tmp = w.view(2, two_i // 2, k).transpose(0, 1).reshape(two_i, k).contiguous()
    w.copy_(tmp)
    del tmp


# --- small-M path: Inductor-style GELU_tanh * up over interleaved pairs ---
if triton is not None:
    try:
        from triton.language.extra import libdevice as _libdevice
    except Exception:  # noqa: BLE001
        _libdevice = None

    @triton.jit
    def _gelu_pairs_kernel(gu_ptr, o_ptr, n_out, BLOCK: tl.constexpr):
        # gu_ptr: the [M, 2I] BF16 interleaved GEMM output viewed as int32: word j = (gate j | up j << 16) (little
        # endian), so one vectorised 4-byte load yields both and BF16 -> fp32 is a shift.
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_out
        v = tl.load(gu_ptr + offs, mask=mask, other=0).to(tl.uint32, bitcast=True)
        g = (v << 16).to(tl.float32, bitcast=True)
        u = ((v >> 16) << 16).to(tl.float32, bitcast=True)
        inner = 0.7978845608028654 * (g + 0.044715 * (g * g * g))
        act = 0.5 * g * (1.0 + _libdevice.tanh(inner))
        tl.store(o_ptr + offs, (act * u).to(o_ptr.dtype.element_ty), mask=mask)


def gelu_pairs(gu, out):
    n = out.numel()
    if n:
        block = 2048
        _gelu_pairs_kernel[(triton.cdiv(n, block),)](gu.view(torch.int32), out, n, BLOCK=block, num_warps=4)
    return out


def reference_act(x2, w_il):
    """Unfused semantics (cuBLAS GEMM rounded to BF16, then fp32 GELU_tanh*up, one rounding)."""
    gu = F.linear(x2, w_il).float()
    g, u = gu[:, 0::2], gu[:, 1::2]
    return (F.gelu(g, approximate="tanh") * u).to(x2.dtype)


# --- fused path: CuTe DSL kernel, compiled once per tile (dynamic layouts) ---
class _Cute:
    def __init__(self):
        import contextlib
        import importlib.util
        import io
        import sys

        path = None
        here = pathlib.Path(__file__).resolve()
        cands = [pathlib.Path(KERNEL_REMOTE)] + [d / KERNEL_REL for d in here.parents]
        for cand in cands:
            if cand.is_file():
                path = cand
                break
        if path is None:
            raise FileNotFoundError(f"{KERNEL_REL} not found (looked in /repo and next to this patch)")
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack

        name = "g4_fused_gemm"
        mod = sys.modules.get(name)
        if mod is None:
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        self.cuda, self.from_dlpack = cuda, from_dlpack
        try:
            max_active = cutlass.utils.HardwareInfo().get_max_active_clusters(1)
        except Exception:  # noqa: BLE001
            max_active = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        pp_mod = None
        if pp_enabled() or mt_enabled():   # the MT table may name PP tiles
            pp_path = None
            for cand in [pathlib.Path("/repo/" + KERNEL_PP_REL)] + [d / KERNEL_PP_REL for d in here.parents]:
                if cand.is_file():
                    pp_path = cand
                    break
            if pp_path is None:
                raise FileNotFoundError(f"{KERNEL_PP_REL} not found (looked in /repo and next to this patch)")
            pp_name = "g4_fused_gemm_pp"
            pp_mod = sys.modules.get(pp_name)
            if pp_mod is None:
                spec = importlib.util.spec_from_file_location(pp_name, pp_path)
                pp_mod = importlib.util.module_from_spec(spec)
                sys.modules[pp_name] = pp_mod
                spec.loader.exec_module(pp_mod)
        self.fns = {}
        k, i = 3840, 15360   # tracing shapes only: layouts are dynamic, so the kernel is not specialised on them
        dev = torch.device("cuda", torch.cuda.current_device())
        xs = torch.empty(256, k, device=dev, dtype=torch.bfloat16)
        ws = torch.empty(2 * i, k, device=dev, dtype=torch.bfloat16)
        os_ = torch.empty(256, i, device=dev, dtype=torch.bfloat16)
        stream = self.stream()
        rnd = round_inputs()
        tiles = dict(TILES, **(SMALL_TILES if small_band() else {}), **(MT_TILES if mt_enabled() else {}))
        for label, tile in tiles.items():
            kern = mod.Sm120FusedMlpKernel(cutlass.Float32, tile, round_inputs=rnd)
            with contextlib.redirect_stdout(io.StringIO()):
                self.fns[label] = cute.compile(kern, self.ct(xs), self.ct(ws), self.ct(os_), max_active, stream)
        if pp_mod is not None:
            for label, kw in PP_TILES.items():
                kern = pp_mod.Sm120FusedMlpPPKernel(cutlass.Float32, round_inputs=rnd, **kw)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.fns[label] = cute.compile(kern, self.ct(xs), self.ct(ws), self.ct(os_), max_active, stream)
        self._w_ct = {}

    def stream(self):
        return self.cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def ct(self, t):
        rows, cols = t.shape
        return self.from_dlpack(t.as_strided((rows, cols, 1), (t.stride(0), 1, rows * t.stride(0))),
                                assumed_align=16).mark_layout_dynamic(leading_dim=1)

    def run(self, x2, w_il, out, label):
        key = (w_il.data_ptr(), tuple(w_il.shape))
        wct = self._w_ct.get(key)
        if wct is None:
            wct = self._w_ct[key] = self.ct(w_il)
        self.fns[label](self.ct(x2), wct, self.ct(out), self.stream())
        return out


_DENSE = None
_DENSE_ON: bool | None = None


def dense_enabled() -> bool:
    """G4_PREFILL_DENSE=1 (with G4_FUSED_MLP=1; read once per process): the prefill_dense runtime next to this file
    (default off)."""
    global _DENSE_ON
    if _DENSE_ON is None:
        _DENSE_ON = os.environ.get(ENV_DENSE, "").strip() == "1"
    return _DENSE_ON


def _dense():
    """The prefill_dense runtime (src/g4bench/patches/prefill_dense.py), loaded by path once."""
    global _DENSE
    if _DENSE is None:
        import importlib.util
        import sys

        name = "g4patch_runtime_prefill_dense"
        mod = sys.modules.get(name)
        if mod is None:
            path = pathlib.Path(__file__).resolve().parent / "prefill_dense.py"
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        _DENSE = mod
    return _DENSE


_CUTE: _Cute | None = None
_INTERLEAVED: set = set()
_OP = None
_CHECKED = False
_ATTACHED: list = []


def gate_up_act_impl(x, w):
    k = x.shape[-1]
    i = w.shape[0] // 2
    x2 = x.reshape(-1, k)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    m = x2.shape[0]
    if w.data_ptr() not in _INTERLEAVED:
        raise RuntimeError(f"{NAME}: gate_up weight was not interleaved at load (process_weights_after_loading hook)")
    out = torch.empty(m, i, device=x.device, dtype=x.dtype)
    if m >= min_m() and _CUTE is not None:
        label = tile_for(m)
        if label in PP_TILES and (i % 8 or out.data_ptr() % 16):
            label = "t128x256x64"
        _CUTE.run(x2, w, out, label)
    elif _CUTE is not None and in_small_band(m):
        _CUTE.run(x2, w, out, SMALL_TILE)
    elif m:
        gelu_pairs(F.linear(x2, w), out)
    return out.view(*x.shape[:-1], i)


def fake_gate_up_act(x, w):
    return x.new_empty(*x.shape[:-1], w.shape[0] // 2)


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
        return gate_up_act_impl(x, w)

    _op.register_fake(fake_gate_up_act)
    _OP = getattr(ns, OP_NAME)
    return _OP


def _check(w_il) -> dict:
    """Both paths, both tiles, on this layer's real (interleaved) weight vs the unfused reference; raises on mismatch."""
    global _CHECKED
    gen = torch.Generator(device=w_il.device).manual_seed(0)
    worst = {}
    band = small_band()
    check_m = CHECK_M + ((band[0], (band[0] + band[1]) // 2 | 1, band[1]) if band else ())
    for m in check_m:
        x = torch.randn(m, w_il.shape[1], device=w_il.device, dtype=w_il.dtype, generator=gen)
        ref = reference_act(x, w_il).float()
        scale = max(float(ref.abs().max()), 1e-6)
        labels = ((list(TILES) + (list(PP_TILES) if pp_enabled() or mt_enabled() else [])
                   + (list(MT_TILES) if mt_enabled() else [])) if m >= min_m()
                  else [SMALL_TILE] if in_small_band(m) else [None])
        for label in labels:
            if label is None:
                got = gelu_pairs(F.linear(x, w_il), torch.empty_like(ref, dtype=x.dtype))
            else:
                got = _CUTE.run(x, w_il, torch.full_like(ref, float("nan"), dtype=x.dtype), label)
            err = float((got.float() - ref).abs().max()) / scale
            worst[f"{label or 'small'}@{m}"] = round(err, 5)
            if not err <= CHECK_TOL:   # also catches NaN (unwritten rows/tiles)
                raise RuntimeError(f"{NAME}: {label or 'small-M path'} at M={m}: rel err {err:.4g} > {CHECK_TOL}")
    torch.cuda.synchronize()
    _CHECKED = True
    return worst


def _after_load(layer) -> None:
    global _CUTE
    w = layer.weight.data
    if w.data_ptr() in _INTERLEAVED:
        return
    if w.dim() != 2 or w.dtype != torch.bfloat16 or not w.is_cuda or not w.is_contiguous() or w.shape[0] % 256:
        raise RuntimeError(f"{NAME}: unexpected gate_up weight {tuple(w.shape)} {w.dtype} {w.device}")
    interleave_(w)
    _INTERLEAVED.add(w.data_ptr())
    if _CUTE is None:
        _CUTE = _Cute()
    if not _CHECKED:
        worst = _check(w)
        logger.info("%s: fused gate_up+GELU*mul on (min M %d, tiles %s, small band %s, pp %s); load check %s", NAME,
                    min_m(), ",".join(TILES), small_band(), pp_enabled(), worst)
        if mt_enabled():
            logger.info("%s: G4_FUSED_MLP_MT table %s", NAME, MT_TABLE)


def attach(mlp, prefix: str, quant_config, hidden_activation: str) -> bool:
    """Route this Gemma4MLP through the fused op (target BF16 layers on CUDA sm_120 only)."""
    if torch is None or triton is None or not torch.cuda.is_available():
        return False
    if not target_layer(prefix, quant_config, hidden_activation):
        return False
    if torch.cuda.get_device_capability() != (12, 0):
        logger.warning("%s: not sm_120; upstream MLP kept", NAME)
        return False
    layer = mlp.gate_up_proj
    qm = getattr(layer, "quant_method", None)
    if qm is None or type(qm).__name__ != "UnquantizedLinearMethod":
        return False
    get_op()
    if dense_enabled():   # G4_PREFILL_DENSE=1: qkv / o / down at prefill sizes on the dense CuTe GEMM
        _dense().install(type(qm))
    if not getattr(qm, "_g4_fmlp_wrapped", False):
        orig = qm.process_weights_after_loading

        def process_weights_after_loading(lyr, _orig=orig):
            _orig(lyr)
            if getattr(lyr, "_g4_fmlp_target", False):
                _after_load(lyr)

        qm.process_weights_after_loading = process_weights_after_loading
        qm._g4_fmlp_wrapped = True
    layer._g4_fmlp_target = True
    _ATTACHED.append(str(prefix))
    if len(_ATTACHED) in (1, 48, 49):
        logger.info("%s: %d MLP(s) attached (latest %s)", NAME, len(_ATTACHED), prefix)
    return True
