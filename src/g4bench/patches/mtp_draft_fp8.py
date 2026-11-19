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
     ``G4_DRAFT_FP8`` is 1/true/on/yes, then loads this file and calls ``build_for(model)``.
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
TOL_VS_DEQUANT = 0.03                 # backend vs fp32 dequant reference (same quantized operands)
TOL_VS_BF16 = 0.12                    # backend vs the original BF16 layer (catches scale/layout bugs, ~0.03 typ.)
RUNTIME_PATH = str(pathlib.Path(__file__).resolve())

# --------------------------------------------------------------------------------------------------- text patch
HELPER_ANCHOR = "logger = init_logger(__name__)\n"
HELPER_TEMPLATE = """\


{marker} (g4inference-optimization-lab image patch): when {env} is set,
# the draft's unquantized linears get FP8 weights at load (per-channel scales, per-token
# activation quant). Unset: upstream.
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
    helper = HELPER_TEMPLATE.format(marker=MARKER, env=ENV, on=ON_VALUES, runtime=runtime_path, name=NAME)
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


def requested(environ=None) -> bool:
    return (os.environ if environ is None else environ).get(ENV, "").strip().lower() in ON_VALUES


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


def _vllm_ops():
    try:
        from vllm import _custom_ops as ops
    except Exception:  # noqa: BLE001
        return None
    return ops


def fp8_linear(x, w_t, ws, bias, backend: str, out_dtype, ops=None):
    """y = x @ W^T (+ bias) with W ~= w_t^T * ws (w_t: FP8 [K, N] column-major, ws: fp32 [N, 1]); BF16/FP16 out."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    if backend == "cutlass":
        xq, xs = ops.scaled_fp8_quant(x2.contiguous(), use_per_token_if_dynamic=True)
        out = ops.cutlass_scaled_mm(xq, w_t, xs, ws, out_dtype=out_dtype, bias=bias)
    elif backend == "torch":
        xq, xs = quantize_act(x2)
        out = torch._scaled_mm(xq, w_t, scale_a=xs, scale_b=ws.view(1, -1), bias=bias, out_dtype=out_dtype)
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
        return fp8_linear(x, layer.weight, layer.g4_weight_scale, bias, self.backend, self.out_dtype, self.ops)

    def process_weights_after_loading(self, layer) -> None:
        return None


def _rel(a, b) -> float:
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def check_layer(backend: str, W, q, s, ops=None, rows=(1, 7, 33), seed: int = 0) -> tuple[bool, str]:
    """Run the backend on random activations (outside graph capture) against the fp32 dequant reference and the
    original BF16 layer. (ok, detail)."""
    N, K = W.shape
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
        xq, xs = quantize_act(x)
        r1 = _rel(got, dequant_mm(xq, xs, w_t, s, torch.float32))
        r2 = _rel(got, torch.nn.functional.linear(x.float(), W.float()))
        worst = (max(worst[0], r1), max(worst[1], r2))
        if r1 > TOL_VS_DEQUANT or r2 > TOL_VS_BF16:
            return False, f"M={m}: rel err {r1:.4f} vs dequant, {r2:.4f} vs bf16"
    return True, f"rel err <= {worst[0]:.4f} vs dequant, {worst[1]:.4f} vs bf16"


def candidate_backends(device, ops=None) -> list[str]:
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
    mod.weight = torch.nn.Parameter(q.t(), requires_grad=False)   # replaces (and frees) the BF16 weight
    mod.g4_weight_scale = torch.nn.Parameter(s, requires_grad=False)
    mod.quant_method = method


def convert(model, backends: list[str] | None = None, ops=None) -> dict:
    """Quantize and swap every target layer of ``model``. Returns a summary dict (also the hook's return value)."""
    layers = target_layers(model)
    summary = {"converted": [], "kept": [], "backend": None, "bytes_before": 0, "bytes_after": 0}
    if not layers:
        return summary
    if os.environ.get("VLLM_BATCH_INVARIANT", "").strip() not in ("", "0"):
        logger.warning("%s: VLLM_BATCH_INVARIANT is set; converted draft linears are not batch-invariant", NAME)
    device = layers[0][1].weight.device
    if ops is None and device.type == "cuda":
        ops = _vllm_ops()
    pending = list(candidate_backends(device, ops) if backends is None else backends)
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


def build_for(model) -> dict | None:
    """Called from the patched ``Gemma4MTP.load_weights``. None = inactive (upstream behaviour)."""
    if not requested():
        return None
    if torch is None:
        raise RuntimeError(f"{NAME}: torch is not importable")
    if type(model).__name__ != "Gemma4MTP":
        logger.warning("%s: %s set but model is %s, not Gemma4MTP; inactive", NAME, ENV, type(model).__name__)
        return None
    summary = convert(model)
    if not summary["converted"]:
        raise RuntimeError(f"{NAME}: {ENV} set but no draft linear could be converted ({summary['kept']})")
    mib = 2 ** 20
    logger.info("%s: %d draft linears -> FP8 (backend %s), %.1f MiB -> %.1f MiB (saved %.1f MiB); kept BF16: %s",
                NAME, len(summary["converted"]), summary["backend"], summary["bytes_before"] / mib,
                summary["bytes_after"] / mib, (summary["bytes_before"] - summary["bytes_after"]) / mib,
                summary["kept"] or "none")
    if summary["backend"] == "reference":
        logger.warning("%s: no CUDA device; using the slow fp32 dequant reference path", NAME)
    return summary
