"""Image patch ``mtp_draft_fp8``: FP8 weights for the Gemma 4 MTP draft model's linear layers, quantized at load.

Target: ``vllm/model_executor/models/gemma4_mtp.py`` of the pinned image (vLLM v0.33.0; github.com/vllm-project/vllm
tag v0.33.0, 600 lines, sha256 30e68a66fa1c21b1...0bedd05, the same file ``mtp_draft_head_q`` edits; the anchors of
the two patches are disjoint, so they apply in either order). Like ``mtp_draft_head_q``, this file is ALSO the
runtime: ``patch_text`` embeds its absolute path (``/opt/g4patches/mtp_draft_fp8.py`` in the image) and the patched
model loads it with ``importlib`` by path, only when the env gate is set.

Why (D-077): each draft pass costs ~0.8 ms at 1K x 1, ~0.37 ms of it draft GEMMs over ~309 MB of BF16 draft layer
weights (floor ~0.21 ms at 1.46 TB/s). FP8 weights halve the bytes read per pass. vLLM's own path is closed:
``Fp8Config`` raises for unserialized checkpoints, and ``get_draft_quant_config`` only forwards a serialized config.

Text edits (anchors verbatim from the v0.33.0 file):
  1. after line 58 ``logger = init_logger(__name__)``: module-level ``_g4_dfp8_apply(model)``; returns None unless
     ``G4_DRAFT_FP8`` is 1/true/on/yes (FP8xFP8) or w8a16 (weight-only), then loads this file and calls
     ``build_for(model)``.
  2. ``Gemma4MTP.load_weights``, line 593 ``loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)``:
     followed by ``self._g4_dfp8 = _g4_dfp8_apply(self)``. That is after every checkpoint tensor is in place and
     before vLLM's ``process_weights_after_loading`` (model_loader/utils.py 139-210, which only calls
     ``process_weights_after_loading`` on ``QuantizeMethodBase`` instances; the replacement method below is not one,
     and ``UnquantizedLinearMethod.process_weights_after_loading`` (layers/linear.py 207-230) is a no-op on CUDA).
     The draft is loaded through exactly this path on Model Runner V2: ``Gemma4Speculator.load_draft_model``
     (v1/worker/gpu/spec_decode/gemma4/speculator.py 55-69) -> ``get_model`` -> loader -> ``Gemma4MTP.load_weights``.
Env unset: ``_g4_dfp8`` is None, nothing is imported, the draft is untouched (upstream behaviour byte-for-byte).

What gets converted (``build_for``): every module under ``model.model`` (``Gemma4MultiTokenPredictor``) whose
``quant_method`` is vLLM's ``UnquantizedLinearMethod`` with a 2-D BF16/FP16 weight, N % 16 == 0 and K % 16 == 0.
For google/gemma-4-12B-it-assistant (hidden 1024, backbone 3840, 16 heads, head_dim 256 sliding / 512 full, 4 layers
[sliding x3, full], intermediate 8192; docs/sources/gemma-4-12B-it-assistant.config.json) that is 18 layers,
154.4 M params, 309 MB BF16 -> 155 MB FP8 (+ fp32 per-channel scales):
  model.pre_projection             ColumnParallelLinear [1024, 7680]   (gemma4_mtp.py 362-369)
  model.post_projection            RowParallelLinear    [3840, 1024]   (371-378)
  model.layers.{0,1,2}.self_attn.q_proj  [4096, 1024], o_proj [1024, 4096]   (183-196, head_dim 256)
  model.layers.3.self_attn.q_proj        [8192, 1024], o_proj [1024, 8192]   (global_head_dim 512)
  model.layers.{0..3}.mlp.gate_up_proj   MergedColumnParallelLinear [16384, 1024]  (gemma4.py 266-272)
  model.layers.{0..3}.mlp.down_proj      RowParallelLinear [1024, 8192]            (gemma4.py 273-279)
Never touched: ``lm_head`` / ``model.embed_tokens`` (the tied head; ``mtp_draft_head_q`` owns it, and the embedding is
replaced by the target's in ``_share_embeddings``), ``masked_embedding``, norms, and anything in the target model.

Scheme (= vLLM's PTPC FP8 layout, layers/quantization/online/fp8.py 377-470): weights e4m3fn with a per-output-channel
fp32 scale amax/448 (clamped at 1/(448*512)), activations quantized per token at run time, BF16 output. Per layer
the parameter ``weight`` is replaced by the FP8 [K, N] column-major view (``q.t()``, what both GEMMs below want),
``g4_weight_scale`` [N, 1] fp32 is added, the BF16 tensor is freed, and ``layer.quant_method`` becomes a
``G4Fp8LinearMethod`` (``LinearBase.forward`` only calls ``quant_method.apply(layer, x, bias)``; linear.py 420, 623,
1815). Backends, tried in order and each numerically checked at load on the real layer before use:
  "cutlass": ``vllm._custom_ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)`` + ``cutlass_scaled_mm``
             (_custom_ops.py 1836, 784; gated on ``cutlass_scaled_mm_supports_fp8(capability)``) - the kernels
             vLLM's own FP8 checkpoints run on sm_89+/sm_120;
  "torch":   torch-op per-token quant + ``torch._scaled_mm`` rowwise (scale_a [M, 1], scale_b [1, N]);
  "reference" (no CUDA only, e.g. CPU tests): dequantize and matmul in fp32.
If no CUDA backend passes on the first layer, ``build_for`` raises: a config that asks for FP8 drafting never
silently runs BF16. A layer that fails a check on an otherwise working backend stays BF16 and is logged.

``G4_DRAFT_FP8=w8a16`` (weight-only, D-088 follow-up): same FP8 weights and scales, but activations stay BF16 and each
linear is ONE launch of the Triton W8A16 kernel ``kernels/w8a16_gemv.py`` (fp8 -> bf16 upcast in registers, fp32
accumulation, split-K with an in-kernel deterministic fix-up for small M; see that file). It is registered as the
custom op ``torch.ops.g4w8a16.linear`` (fake impl -> empty [M, N]), so dynamo/torch.compile treat it as opaque. The
kernel file is not in the image's patch dir: it is loaded by path from the repo checkout (``/repo/kernels`` in the
Modal containers, ``<repo>/kernels`` locally). Only backend "w8a16" is tried (CUDA; "w8a16_reference" = fp32
dequant matmul without activation quant, CPU tests only); if it fails the load-time check on the first layer,
``build_for`` raises (never falls back to FP8xFP8 or BF16). The check runs M = 1, 7, 33 plus 4, 16, 32, 64, 100 so
every M-bucket kernel variant is compiled before CUDA-graph capture; the split-K workspace (fp32, ~8 MB) and its
self-resetting counters are allocated at load. Draft linears have no bias in v0.33.0 (gemma4_mtp.py: pre/post
projection ``bias=False``, q/o ``bias=config.attention_bias`` = false for the assistant; gemma4.py Gemma4MLP
``bias=False``); a bias, if present, is one extra add.

``G4_DRAFT_FUSED_MLP`` (D-104 plan, needs ``G4_DRAFT_FP8=w8a16``; unset = everything above, byte for byte): after the
conversion every draft ``Gemma4MLP`` (gemma4.py 256-286: gate_up -> ``GeluAndMul(approximate="tanh")`` -> down) gets
a forward that calls ONE opaque custom op, ``torch.ops.g4w8a16.mlp`` (``kernels/draft_mlp_fused.py``, loaded by path
like the W8A16 kernel). For M <= ``fused_max_m()`` rows (32, or G4_DRAFT_W8A16_MAX_M if smaller) it runs the fused
kernels: 1/true/on/yes = mode "two" (gate_up with the GELU_tanh*up epilogue writing only the [M, 8192] activated
intermediate, then the W8A16 down launch: 3 launches -> 2); ``single`` = mode "single" (one launch; down programs
wait on a done-counter, relying on in-order block dispatch: see that file). Above, inside the same op, the unfused
sequence: cuBLAS BF16 above G4_DRAFT_W8A16_MAX_M when the BF16 copy is kept (as linear_hybrid), else W8A16. The
module's class is swapped for a subclass overriding only ``forward``; nothing else in the layer changes. Before the
conversion frees the BF16 weights, fp32 reference outputs of each MLP are computed on fixed random inputs at
M = 1, 4, 7, 16, 32, 33 (every fused bucket, so every kernel variant compiles before graph capture, plus the
fallback); after it, the fused forward must match the module's original (unfused W8A16) forward to 1e-2 relative
and the BF16 reference to TOL_VS_BF16, or ``build_for`` raises (no silent fallback). RMSNorm is NOT folded into the
GEMV prologue: every draft norm already sits in an Inductor kernel that also does a residual add (or the previous
layer's post-norm + add + layer_scalar) whose output is still needed, so folding the norm would remove no launch.

Lossless for the served output: the draft only proposes tokens; the target verifies each one (greedy: accepted iff
equal to the target argmax; sampled: rejection sampling restores the target distribution for any proposal). Only
acceptance length (speed) can change. Admissibility class (b), like ``mtp_draft_head_q``.

CUDA graphs / torch.compile: ``G4Fp8LinearMethod.apply`` has no host sync, no ``.item()``, no data-dependent control
flow, and only allocates outputs (``torch.empty`` inside the vLLM ops: graph pool under capture). Shapes depend only
on the token count. Everything else (quantization, checks, backend choice) happens once at load, before capture.
The ops are the ones vLLM traces in its own FP8 models (custom ops with fake impls), or plain torch ops.

Risks / unverified (CPU-only authoring; nothing here has run on a GPU inside vLLM):
  * Speed: each converted linear adds one per-token activation-quant kernel (18 per draft pass, a few us each unless
    vLLM's compile passes fuse it into the preceding RMSNorm); at M <= 64 the FP8 CUTLASS kernel's efficiency on
    sm_120 is unmeasured, so the ~0.15 ms/pass ideal saving may shrink or vanish. Needs a profile + paired run.
  * Acceptance: FP8 weights + FP8 activations perturb the draft hidden states (typ. ~2-4 % relative error per GEMM);
    acceptance length may drop slightly. Measure against ``vllm-0.33.0-v2-lead``.
  * vLLM compile fusion passes may pattern-match ``scaled_fp8_quant`` after RMSNorm and fuse it (same math).
  * ``VLLM_BATCH_INVARIANT`` is not honoured for converted layers (warned at load).
  * Weight reload / RL weight sync of the draft is not supported (the new parameters have no weight_loader).
  * Assumes token count >= 1 per call (vLLM pads every draft launch).
  * w8a16: the Triton kernel, its sm_120 speed, the split-K fix-up's memory ordering and its behaviour under vLLM's
    torch.compile + CUDA graphs are unverified until kernels/w8a16_gemv_bench.py and a serving run have passed.
"""

from __future__ import annotations

import logging
import os
import pathlib

NAME = "mtp_draft_fp8"
MODULE = "vllm"
RELPATH = "model_executor/models/gemma4_mtp.py"  # relative to the vllm package directory
MARKER = "# g4bench:mtp_draft_fp8"
ENV = "G4_DRAFT_FP8"
ON_VALUES = ("1", "true", "on", "yes")
FP8_MAX = 448.0
MIN_SCALE = 1.0 / (FP8_MAX * 512.0)   # vLLM's channel-scale floor (online/fp8.py _fp8_channel_scale)
ALIGN = 16                            # CUTLASS / _scaled_mm: N and K multiples of 16
SKIP_PARTS = ("lm_head", "embed_tokens", "masked_embedding")
CUDA_BACKENDS = ("cutlass", "torch")
W8A16_VALUES = ("w8a16",)             # G4_DRAFT_FP8=w8a16: weight-only FP8, BF16 activations, Triton kernel
W8A16_BACKENDS = ("w8a16", "w8a16_reference")
TOL_VS_DEQUANT = 0.03                 # backend vs fp32 dequant reference (same quantized operands)
TOL_W8A16_VS_DEQUANT = 0.01           # w8a16 vs fp32 dequant reference (only output rounding + sum order differ)
TOL_VS_BF16 = 0.12                    # backend vs the original BF16 layer (catches scale/layout bugs, ~0.03 typ.)
CHECK_ROWS = (1, 7, 33)
W8A16_CHECK_ROWS = (1, 4, 7, 16, 32, 33, 64, 100)  # + one M per kernel bucket (compiled before graph capture)
RUNTIME_PATH = str(pathlib.Path(__file__).resolve())
KERNEL_FILE = "w8a16_gemv.py"
KERNEL_MODULE = "g4_w8a16_gemv"
KERNEL_REMOTE = "/repo/kernels/" + KERNEL_FILE   # modal_app.REPO_REMOTE: the repo is mounted in every container
ENV_FUSED_MLP = "G4_DRAFT_FUSED_MLP"
FUSED_SINGLE_VALUES = ("single",)
FUSED_FILE = "draft_mlp_fused.py"
FUSED_MODULE = "g4_draft_mlp_fused"
FUSED_MAX_ROWS = 32                   # fused kernels serve M <= 32 (the bench's range); above: unfused, inside the op
FUSED_CHECK_ROWS = (1, 4, 7, 16, 32, 33)
TOL_FUSED_VS_UNFUSED = 0.01           # fused vs the module's original W8A16 forward (rounding of gate_up/h differs)
MLP_CLASS = "Gemma4MLP"

# --------------------------------------------------------------------------------------------------- text patch
HELPER_ANCHOR = "logger = init_logger(__name__)\n"
HELPER_TEMPLATE = """\


{marker} (g4inference-optimization-lab image patch): when {env} is set,
# the draft's unquantized linears get FP8 weights at load (per-channel scales; per-token
# activation quant, or BF16 activations for w8a16). Unset: upstream.
_G4_DFP8_RUNTIME = {runtime!r}


def _g4_dfp8_apply(model):
    import os

    if os.environ.get("{env}", "").strip().lower() not in {on!r}:
        return None
    import importlib.util
    import sys

    name = "g4patch_runtime_{name}"
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, _G4_DFP8_RUNTIME)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod.build_for(model)
"""

LOAD_ANCHOR = "        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)\n"
LOAD_NEW = LOAD_ANCHOR + f"        self._g4_dfp8 = _g4_dfp8_apply(self)  {MARKER}\n"


def edits(runtime_path: str = RUNTIME_PATH) -> tuple[tuple[str, str], ...]:
    """(anchor, replacement) pairs; anchors occur exactly once in the unpatched file and replacements keep them."""
    helper = HELPER_TEMPLATE.format(marker=MARKER, env=ENV, on=ON_VALUES + W8A16_VALUES, runtime=runtime_path,
                                    name=NAME)
    return ((HELPER_ANCHOR, HELPER_ANCHOR + helper), (LOAD_ANCHOR, LOAD_NEW))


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
torch = None
if __name__ != "g4patch_" + NAME:
    try:
        import torch
    except Exception:  # noqa: BLE001
        torch = None

logger = logging.getLogger("vllm.g4patch." + NAME)


def mode(environ=None) -> str | None:
    """None (unset/other: upstream), "fp8" (1/true/on/yes: FP8 weights + FP8 activations) or "w8a16"."""
    v = (os.environ if environ is None else environ).get(ENV, "").strip().lower()
    if v in ON_VALUES:
        return "fp8"
    if v in W8A16_VALUES:
        return "w8a16"
    return None


def requested(environ=None) -> bool:
    return mode(environ) is not None


def fused_mlp_mode(environ=None) -> str | None:
    """G4_DRAFT_FUSED_MLP: None (unset/other: unfused), "two" (1/true/on/yes) or "single"."""
    v = (os.environ if environ is None else environ).get(ENV_FUSED_MLP, "").strip().lower()
    if v in ON_VALUES:
        return "two"
    if v in FUSED_SINGLE_VALUES:
        return "single"
    return None


def fused_max_m(w8a16_max_m: int | None = None) -> int:
    """Rows up to which the fused kernels run: FUSED_MAX_ROWS, or G4_DRAFT_W8A16_MAX_M when that is smaller."""
    mm = W8A16_MAX_M if w8a16_max_m is None else w8a16_max_m
    return min(FUSED_MAX_ROWS, mm) if mm > 0 else FUSED_MAX_ROWS


def kernel_paths(runtime_path: str = RUNTIME_PATH, fname: str = KERNEL_FILE) -> list[str]:
    """Where a kernel file (default the W8A16 one) may live: next to this file (if ever copied), <repo>/kernels when
    this file runs from the repo (src/g4bench/patches), then the Modal repo mount."""
    here = pathlib.Path(runtime_path).parent
    cands = [str(here / fname)]
    if here.name == "patches" and here.parent.name == "g4bench" and len(here.parents) >= 3:
        cands.append(str(here.parents[2] / "kernels" / fname))   # <repo>/src/g4bench/patches -> <repo>
    cands.append("/repo/kernels/" + fname)
    out: list[str] = []
    for c in cands:
        if c not in out:
            out.append(c)
    return out


_W8A16 = None       # the loaded kernel module
_W8A16_OP = None    # torch.ops.g4w8a16.linear (set by load_kernel)
_W8A16_HYB = None   # torch.ops.g4w8a16.linear_hybrid (set by load_kernel when W8A16_MAX_M > 0)
# D-089: rows above which a w8a16 layer runs cuBLAS BF16 on a kept BF16 copy (0 = always W8A16, BF16 freed).
W8A16_MAX_M = int(os.environ.get("G4_DRAFT_W8A16_MAX_M") or 0)


def _import_by_path(modname: str, tried: list[str], what: str):
    """sys.modules[modname], else the first existing file of ``tried`` imported under that name. Raises if none."""
    import importlib.util
    import sys

    mod = sys.modules.get(modname)
    if mod is not None:
        return mod
    path = next((p for p in tried if os.path.isfile(p)), None)
    if path is None:
        raise RuntimeError(f"{NAME}: {what} kernel file not found (tried {tried})")
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(modname, None)
        raise
    return mod


def load_kernel(paths=None):
    """Import kernels/w8a16_gemv.py by path (once per process) and register its custom op. Raises if not found."""
    global _W8A16, _W8A16_OP, _W8A16_HYB
    if _W8A16 is not None:
        return _W8A16
    mod = _import_by_path(KERNEL_MODULE, list(paths or kernel_paths()), "W8A16")
    _W8A16_OP = mod.get_op()
    if W8A16_MAX_M > 0:
        _W8A16_HYB = mod.get_hybrid_op()
    _W8A16 = mod
    return mod


_FUSED = None       # the loaded fused-MLP kernel module
_FUSED_OP = None    # torch.ops.g4w8a16.mlp


def load_fused_kernel(paths=None):
    """Import kernels/draft_mlp_fused.py by path (after w8a16_gemv, which it builds on) and register
    ``torch.ops.g4w8a16.mlp``. Raises if not found."""
    global _FUSED, _FUSED_OP
    if _FUSED is not None:
        return _FUSED
    load_kernel()
    mod = _import_by_path(FUSED_MODULE, list(paths or kernel_paths(fname=FUSED_FILE)), "fused MLP")
    _FUSED_OP = mod.get_op()
    _FUSED = mod
    return mod


def _fp8():
    return torch.float8_e4m3fn


def quantize_weight(W, chunk_rows: int = 4096):
    """[N, K] BF16/FP16 -> (q [N, K] e4m3fn contiguous, s [N, 1] fp32): W ~= q * s, per output channel.
    Row-chunked so the fp32 transient stays bounded (<= chunk_rows * K * 4 bytes)."""
    N, K = W.shape
    q = torch.empty((N, K), dtype=_fp8(), device=W.device)
    s = torch.empty((N, 1), dtype=torch.float32, device=W.device)
    for r0 in range(0, N, chunk_rows):
        wf = W[r0:r0 + chunk_rows].float()
        sc = (wf.abs().amax(1, keepdim=True) / FP8_MAX).clamp_min(MIN_SCALE)
        q[r0:r0 + chunk_rows] = (wf / sc).clamp(-FP8_MAX, FP8_MAX).to(_fp8())
        s[r0:r0 + chunk_rows] = sc
    return q, s


def dequantize_weight(q, s):
    """fp32 [N, K] from quantize_weight's (q, s)."""
    return q.float() * s.float()


def quantize_act(x2):
    """Dynamic per-token FP8 of a 2-D activation: (xq [M, K] e4m3fn, xs [M, 1] fp32). Torch ops only."""
    xf = x2.float()
    xs = (xf.abs().amax(-1, keepdim=True) / FP8_MAX).clamp_min(MIN_SCALE)
    return (xf / xs).clamp(-FP8_MAX, FP8_MAX).to(_fp8()), xs


def dequant_mm(xq, xs, w_t, ws, out_dtype, bias=None):
    """fp32 reference of the scaled GEMM: (xq * xs) @ (w_t * ws^T) (+ bias), rounded to out_dtype."""
    out = (xq.float() * xs) @ (w_t.float() * ws.reshape(1, -1).float())
    if bias is not None:
        out = out + bias.float()
    return out.to(out_dtype)


def w8a16_ref(x2, w_t, ws, out_dtype, bias=None):
    """fp32 reference of the weight-only GEMM: x @ (w_t * ws^T) (+ bias), activations NOT quantized."""
    out = x2.float() @ (w_t.float() * ws.reshape(1, -1).float())
    if bias is not None:
        out = out + bias.float()
    return out.to(out_dtype)


def _vllm_ops():
    try:
        from vllm import _custom_ops as ops
    except Exception:  # noqa: BLE001
        return None
    return ops


def fp8_linear(x, w_t, ws, bias, backend: str, out_dtype, ops=None, w_bf16=None):
    """y = x @ W^T (+ bias) with W ~= w_t^T * ws (w_t: FP8 [K, N] column-major, ws: fp32 [N, 1]); BF16/FP16 out."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    if backend == "cutlass":
        xq, xs = ops.scaled_fp8_quant(x2.contiguous(), use_per_token_if_dynamic=True)
        out = ops.cutlass_scaled_mm(xq, w_t, xs, ws, out_dtype=out_dtype, bias=bias)
    elif backend == "torch":
        xq, xs = quantize_act(x2)
        out = torch._scaled_mm(xq, w_t, scale_a=xs, scale_b=ws.view(1, -1), bias=bias, out_dtype=out_dtype)
    elif backend == "w8a16":
        if w_bf16 is not None:                    # D-089: cuBLAS BF16 above W8A16_MAX_M rows (decided inside the op)
            out = _W8A16_HYB(x2, w_t.t(), ws, w_bf16, W8A16_MAX_M)
        else:
            out = _W8A16_OP(x2, w_t.t(), ws)      # one Triton launch; w_t.t() is the contiguous FP8 [N, K]
        if out.dtype != out_dtype:
            out = out.to(out_dtype)
        if bias is not None:
            out = out + bias
    elif backend == "w8a16_reference":
        out = w8a16_ref(x2, w_t, ws, out_dtype, bias)
    elif backend == "reference":
        xq, xs = quantize_act(x2)
        out = dequant_mm(xq, xs, w_t, ws, out_dtype, bias)
    else:
        raise ValueError(f"{NAME}: unknown backend {backend!r}")
    return out.view(*shape[:-1], w_t.shape[1])


class G4Fp8LinearMethod:
    """Duck-typed replacement for ``UnquantizedLinearMethod`` on one converted layer (only ``apply`` is called at run
    time). Deliberately not a ``QuantizeMethodBase``: vLLM's post-load pass then leaves the layer alone."""

    def __init__(self, backend: str, out_dtype, ops=None, orig=None):
        self.backend, self.out_dtype, self.ops, self.orig = backend, out_dtype, ops, orig

    def apply(self, layer, x, bias=None):
        return fp8_linear(x, layer.weight, layer.g4_weight_scale, bias, self.backend, self.out_dtype, self.ops,
                          getattr(layer, "g4_weight_bf16", None))

    def process_weights_after_loading(self, layer) -> None:
        return None


def _rel(a, b) -> float:
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def check_layer(backend: str, W, q, s, ops=None, rows=None, seed: int = 0) -> tuple[bool, str]:
    """Run the backend on random activations (outside graph capture) against the fp32 dequant reference and the
    original BF16 layer. (ok, detail)."""
    N, K = W.shape
    weight_only = backend in W8A16_BACKENDS
    if rows is None:
        rows = W8A16_CHECK_ROWS if weight_only else CHECK_ROWS
    tol1 = TOL_W8A16_VS_DEQUANT if weight_only else TOL_VS_DEQUANT
    g = torch.Generator(device=W.device).manual_seed(seed)
    w_t = q.t()
    worst = (0.0, 0.0)
    for m in rows:
        x = torch.randn(m, K, device=W.device, generator=g).to(W.dtype)
        try:
            got = fp8_linear(x, w_t, s, None, backend, W.dtype, ops)
        except Exception as e:  # noqa: BLE001 - any failure means "not this backend"
            return False, f"{type(e).__name__}: {e}"
        if got.shape != (m, N) or got.dtype != W.dtype or not bool(torch.isfinite(got).all()):
            return False, f"bad output {tuple(got.shape)} {got.dtype}"
        if weight_only:
            r1 = _rel(got, w8a16_ref(x, w_t, s, torch.float32))
        else:
            xq, xs = quantize_act(x)
            r1 = _rel(got, dequant_mm(xq, xs, w_t, s, torch.float32))
        r2 = _rel(got, torch.nn.functional.linear(x.float(), W.float()))
        worst = (max(worst[0], r1), max(worst[1], r2))
        if r1 > tol1 or r2 > TOL_VS_BF16:
            return False, f"M={m}: rel err {r1:.4f} vs dequant, {r2:.4f} vs bf16"
    return True, f"rel err <= {worst[0]:.4f} vs dequant, {worst[1]:.4f} vs bf16"


def candidate_backends(device, ops=None, mode: str = "fp8") -> list[str]:
    if mode == "w8a16":
        return ["w8a16"] if device.type == "cuda" else ["w8a16_reference"]
    if device.type != "cuda":
        return ["reference"]
    out = []
    if ops is not None:
        try:
            major, minor = torch.cuda.get_device_capability(device)
            if ops.cutlass_scaled_mm_supports_fp8(major * 10 + minor):
                out.append("cutlass")
        except Exception:  # noqa: BLE001
            pass
    if hasattr(torch, "_scaled_mm"):
        out.append("torch")
    return out


def target_layers(model) -> list[tuple[str, object]]:
    """(name, module) of the draft's unquantized linears under ``model.model``; see the module docstring."""
    root = getattr(model, "model", None)
    if root is None:
        return []
    found = []
    for name, mod in root.named_modules():
        full = f"model.{name}" if name else "model"
        if any(p in full.split(".") for p in SKIP_PARTS):
            continue
        qm = getattr(mod, "quant_method", None)
        if qm is None or type(qm).__name__ != "UnquantizedLinearMethod":
            continue
        w = getattr(mod, "weight", None)
        if w is None or getattr(w, "dim", lambda: 0)() != 2:
            continue
        found.append((full, mod))
    return found


def convert_layer(mod, q, s, method) -> None:
    if method.backend == "w8a16" and W8A16_MAX_M > 0:
        # D-089: keep the BF16 weight for batches above W8A16_MAX_M rows (cuBLAS wins there); +1x BF16 bytes.
        mod.g4_weight_bf16 = torch.nn.Parameter(mod.weight.data, requires_grad=False)
    mod.weight = torch.nn.Parameter(q.t(), requires_grad=False)   # replaces (and frees, unless kept) the BF16 weight
    mod.g4_weight_scale = torch.nn.Parameter(s, requires_grad=False)
    mod.quant_method = method


def convert(model, backends: list[str] | None = None, ops=None, mode: str = "fp8") -> dict:
    """Quantize and swap every target layer of ``model``. Returns a summary dict (also the hook's return value)."""
    layers = target_layers(model)
    summary = {"converted": [], "kept": [], "backend": None, "bytes_before": 0, "bytes_after": 0, "mode": mode}
    if not layers:
        return summary
    if os.environ.get("VLLM_BATCH_INVARIANT", "").strip() not in ("", "0"):
        logger.warning("%s: VLLM_BATCH_INVARIANT is set; converted draft linears are not batch-invariant", NAME)
    device = layers[0][1].weight.device
    if ops is None and device.type == "cuda" and mode != "w8a16":
        ops = _vllm_ops()
    pending = list(candidate_backends(device, ops, mode) if backends is None else backends)
    if "w8a16" in pending:
        kern = load_kernel()
        shapes = sorted({tuple(m.weight.shape) for _, m in layers})
        # Before any graph capture: the kernel itself only ever allocates its output.
        summary["w8a16_workspace"] = kern.ensure_workspace(device, shapes)
    failures: list[str] = []
    with torch.no_grad():
        for full, mod in layers:
            W = mod.weight.data
            N, K = W.shape
            if W.dtype not in (torch.bfloat16, torch.float16) or N % ALIGN or K % ALIGN or not W.is_contiguous():
                summary["kept"].append((full, f"{W.dtype} {tuple(W.shape)} unsupported"))
                continue
            q, s = quantize_weight(W)
            ok, detail = False, "no backend"
            while pending:
                ok, detail = check_layer(pending[0], W, q, s, ops)
                if ok or summary["backend"] is not None:
                    break  # once a backend is chosen, a failing layer stays BF16 instead of switching backends
                failures.append(f"{pending[0]}: {detail}")
                pending.pop(0)
            if not ok:
                if summary["backend"] is None:
                    raise RuntimeError(f"{NAME}: no FP8 backend works on {full} {tuple(W.shape)}: {failures}")
                summary["kept"].append((full, detail))
                continue
            summary["backend"] = pending[0]
            summary["bytes_before"] += W.numel() * W.element_size()
            summary["bytes_after"] += q.numel() * q.element_size() + s.numel() * s.element_size()
            convert_layer(mod, q, s, G4Fp8LinearMethod(pending[0], W.dtype, ops, orig=mod.quant_method))
            summary["converted"].append((full, (N, K)))
            del W
    return summary


# ------------------------------------------------------------------------------------- fused MLP (G4_DRAFT_FUSED_MLP)
def gelu_tanh_mul_ref(gu):
    """fp32 [M, 2I] -> GELU_tanh(gu[:, :I]) * gu[:, I:] (vLLM GeluAndMul(approximate="tanh"))."""
    i = gu.shape[-1] // 2
    return torch.nn.functional.gelu(gu[..., :i], approximate="tanh") * gu[..., i:]


def mlp_ref(x2, gu_t, gu_s, d_t, d_s, out_dtype, round_h: bool = True):
    """fp32 reference of the fused W8A16 MLP on the patch's operands (FP8 [K, N] column-major views + [N, 1] scales).
    round_h: the activated intermediate is rounded to x2.dtype, as in the kernel (the down GEMV's BF16 operand)."""
    gu = x2.float() @ (gu_t.float() * gu_s.reshape(1, -1).float())
    h = gelu_tanh_mul_ref(gu)
    if round_h:
        h = h.to(x2.dtype).float()
    return (h @ (d_t.float() * d_s.reshape(1, -1).float())).to(out_dtype)


def bf16_mlp_ref(x2, w_gu, w_d):
    """fp32 output of the original BF16 MLP (weights [N, K]); no intermediate rounding."""
    gu = torch.nn.functional.linear(x2.float(), w_gu.float())
    return torch.nn.functional.linear(gelu_tanh_mul_ref(gu), w_d.float())


def target_mlps(model) -> list[tuple[str, object]]:
    """(name, module) of every vLLM ``Gemma4MLP`` under ``model.model`` (one per draft layer)."""
    root = getattr(model, "model", None)
    if root is None:
        return []
    return [(f"model.{n}", m) for n, m in root.named_modules()
            if type(m).__name__ == MLP_CLASS and hasattr(m, "gate_up_proj") and hasattr(m, "down_proj")]


def snapshot_mlp_refs(model, rows=FUSED_CHECK_ROWS, seed: int = 11) -> dict:
    """Before conversion (BF16 weights still present): {mlp name: [(x, fp32 reference output)]} on random inputs."""
    refs = {}
    with torch.no_grad():
        for name, mlp in target_mlps(model):
            w_gu, w_d = mlp.gate_up_proj.weight.data, mlp.down_proj.weight.data
            g = torch.Generator(device=w_gu.device).manual_seed(seed)
            refs[name] = []
            for m in rows:
                x = torch.randn(m, w_gu.shape[1], device=w_gu.device, generator=g).to(w_gu.dtype)
                refs[name].append((x, bf16_mlp_ref(x, w_gu, w_d)))
    return refs


def _fused_mlp_forward(self, x):
    """Replacement ``Gemma4MLP.forward``: one opaque op (CUDA) or the fp32 reference (CPU tests)."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    gu, dn = self.gate_up_proj, self.down_proj
    if self.g4_fused_backend == "w8a16":
        wgu, wd = getattr(gu, "g4_weight_bf16", None), getattr(dn, "g4_weight_bf16", None)
        if wgu is None or wd is None:
            wgu = wd = self.g4_empty
        y = _FUSED_OP(x2, gu.weight.t(), gu.g4_weight_scale, dn.weight.t(), dn.g4_weight_scale, wgu, wd,
                      self.g4_fused_max_m, self.g4_w8a16_max_m, self.g4_fused_single)
    else:
        y = mlp_ref(x2, gu.weight, gu.g4_weight_scale, dn.weight, dn.g4_weight_scale, x.dtype)
    return y.view(*shape[:-1], y.shape[-1])


_FUSED_CLASSES: dict = {}


def _fused_class(base):
    """Subclass of the vLLM MLP class overriding only ``forward`` (one per base class)."""
    cls = _FUSED_CLASSES.get(base)
    if cls is None:
        cls = type("G4FusedW8A16" + base.__name__, (base,), {"forward": _fused_mlp_forward, "g4_unfused_cls": base})
        _FUSED_CLASSES[base] = cls
    return cls


def install_fused_mlp(model, refs: dict, fmode: str, backend: str) -> dict:
    """Swap every converted draft MLP to the fused forward and check it (raises on any failure)."""
    mlps = target_mlps(model)
    if not mlps:
        raise RuntimeError(f"{NAME}: {ENV_FUSED_MLP} set but no {MLP_CLASS} found under the draft model")
    if backend not in W8A16_BACKENDS:
        raise RuntimeError(f"{NAME}: {ENV_FUSED_MLP} needs the w8a16 backend, got {backend!r}")
    out = {"mode": fmode, "fused_max_m": fused_max_m(), "mlps": [], "workspace": None}
    for name, mlp in mlps:
        for lin in (mlp.gate_up_proj, mlp.down_proj):
            qm = getattr(lin, "quant_method", None)
            if not isinstance(qm, G4Fp8LinearMethod) or qm.backend != backend:
                raise RuntimeError(f"{NAME}: {name}: {type(qm).__name__} linear was not converted to {backend}")
            if getattr(lin, "bias", None) is not None:
                raise RuntimeError(f"{NAME}: {name}: fused MLP does not support a bias")
        approx = getattr(getattr(mlp, "act_fn", None), "approximate", None)
        if approx != "tanh":
            raise RuntimeError(f"{NAME}: {name}: activation {type(getattr(mlp, 'act_fn', None)).__name__} "
                               f"approximate={approx!r}; the fused kernel implements GELU tanh * up only")
        if name not in refs:
            raise RuntimeError(f"{NAME}: {name}: no pre-conversion reference")
    if backend == "w8a16":
        kern = load_fused_kernel()
        shapes = sorted({(m.gate_up_proj.weight.shape[1] // 2, m.gate_up_proj.weight.shape[0],
                          m.down_proj.weight.shape[1]) for _, m in mlps})   # (I, K, N) from the [K, N] views
        out["workspace"] = [kern.ensure_workspace(mlps[0][1].gate_up_proj.weight.device, i, k, n)
                            for i, k, n in shapes]   # before any graph capture
    with torch.no_grad():
        for name, mlp in mlps:
            gu = mlp.gate_up_proj
            mlp.register_buffer("g4_empty", torch.empty(0, dtype=gu.quant_method.out_dtype,
                                                        device=gu.weight.device), persistent=False)
            mlp.g4_fused_backend = backend
            mlp.g4_fused_max_m = fused_max_m()
            mlp.g4_w8a16_max_m = W8A16_MAX_M
            mlp.g4_fused_single = int(fmode == "single")
            base = type(mlp)
            mlp.__class__ = _fused_class(base)
            worst = (0.0, 0.0)
            for x, ref in refs[name]:
                got = mlp(x)
                unf = base.forward(mlp, x)      # the module's original forward on the converted W8A16 linears
                ok = got.shape == ref.shape and got.dtype == x.dtype and bool(torch.isfinite(got).all())
                r1, r2 = (_rel(got, unf), _rel(got, ref)) if ok else (float("inf"), float("inf"))
                worst = (max(worst[0], r1), max(worst[1], r2))
                if not ok or r1 > TOL_FUSED_VS_UNFUSED or r2 > TOL_VS_BF16:
                    mlp.__class__ = base
                    raise RuntimeError(f"{NAME}: fused MLP check failed on {name} at M={x.shape[0]}: "
                                       f"{tuple(got.shape)} {got.dtype}, rel err {r1:.4f} vs unfused, {r2:.4f} vs bf16")
            out["mlps"].append((name, f"rel err <= {worst[0]:.4f} vs unfused, {worst[1]:.4f} vs bf16"))
    logger.info("%s: %s=%s -> %d draft MLPs fused (M <= %d; backend %s): %s", NAME, ENV_FUSED_MLP, fmode,
                len(out["mlps"]), out["fused_max_m"], backend, out["mlps"])
    return out


def build_for(model) -> dict | None:
    """Called from the patched ``Gemma4MTP.load_weights``. None = inactive (upstream behaviour)."""
    if not requested():
        return None
    if torch is None:
        raise RuntimeError(f"{NAME}: torch is not importable")
    if type(model).__name__ != "Gemma4MTP":
        logger.warning("%s: %s set but model is %s, not Gemma4MTP; inactive", NAME, ENV, type(model).__name__)
        return None
    fmode = fused_mlp_mode()
    if fmode is not None and mode() != "w8a16":
        raise RuntimeError(f"{NAME}: {ENV_FUSED_MLP}={fmode} needs {ENV}=w8a16 (got {mode()!r})")
    refs = snapshot_mlp_refs(model) if fmode is not None else None   # before convert() frees the BF16 weights
    summary = convert(model, mode=mode())
    if not summary["converted"]:
        raise RuntimeError(f"{NAME}: {ENV} set but no draft linear could be converted ({summary['kept']})")
    mib = 2 ** 20
    logger.info("%s: %d draft linears -> FP8 weights (mode %s, backend %s), %.1f MiB -> %.1f MiB (saved %.1f MiB); kept BF16: %s",
                NAME, len(summary["converted"]), summary["mode"], summary["backend"], summary["bytes_before"] / mib,
                summary["bytes_after"] / mib, (summary["bytes_before"] - summary["bytes_after"]) / mib,
                summary["kept"] or "none")
    if summary["backend"] == "reference":
        logger.warning("%s: no CUDA device; using the slow fp32 dequant reference path", NAME)
    if fmode is not None:
        summary["fused_mlp"] = install_fused_mlp(model, refs, fmode, summary["backend"])
    summary["draft_attn_window"] = limit_draft_attention(model)
    return summary


# D-093: the draft only proposes tokens (the target verifies every one), so its attention may be approximate. Each
# draft pass re-reads the target's KV through the 4 shared-KV draft layers (D-092: ~2.4 ms per step at 1K x 16).
# G4_DRAFT_ATTN_WINDOW=N shrinks every draft sliding-window attention layer to the last N tokens (full-attention
# draft layers are left alone): unified_attention
# derives its tile loop bounds from SLIDING_WINDOW, so older KV tiles are not read at all. Unset/0: upstream windows.
ENV_DRAFT_WINDOW = "G4_DRAFT_ATTN_WINDOW"


def limit_draft_attention(model, environ=None) -> list:
    raw = (environ if environ is not None else os.environ).get(ENV_DRAFT_WINDOW, "").strip()
    n = int(raw) if raw else 0
    if n <= 0:
        return []
    changed = []
    for name, mod in model.named_modules():
        impl = getattr(mod, "impl", None)
        sw = getattr(impl, "sliding_window", None)
        if not (isinstance(sw, tuple) and len(sw) == 2):
            continue
        old = sw[0] + 1 if sw[0] >= 0 else None          # window in tokens, None = full attention
        if old is None:
            # Full-attention (head_dim 512) layers keep full attention: a windowed head_dim-512 variant of
            # unified_attention needs 116 KB shared memory on sm_120 (limit 99 KB; first dwin256 run, D-093).
            continue
        if old <= n:
            continue                                      # never widen a window
        impl.sliding_window = (n - 1, 0)                  # causal: keys within the last n positions
        changed.append((name, old, n))
    logger.info("%s: %s=%d -> %d draft attention layers windowed: %s", NAME, ENV_DRAFT_WINDOW, n, len(changed),
                [(c[0].rsplit(".", 2)[-2] if "." in c[0] else c[0], c[1]) for c in changed])
    if not changed:
        raise RuntimeError(f"{NAME}: {ENV_DRAFT_WINDOW}={n} set but no draft attention layer was found to window")
    return changed
