"""Image patch ``prefill_gemm_tune``: prefill-sized BF16 linears of the target model on TunableOp-tuned GEMMs (D-097).

Target: ``vllm/model_executor/layers/linear.py`` of the pinned image (vLLM v0.33.0; byte-identical to
github.com/vllm-project/vllm tag v0.33.0, 1833 lines, sha256 d4b97d850eb8bdee...0173f8b4d4). Like the other runtime
patches this file is ALSO the runtime: ``patch_text`` embeds its absolute path (``/opt/g4patches/prefill_gemm_tune.py``
in the image) and the patched module loads it with ``importlib`` by path, only when ``G4_PREFILL_GEMM_TUNE=1``.

Why (D-097): on the RTX PRO 6000 Blackwell (sm_120) cuBLAS's default heuristic runs Gemma 4 12B's linears at
M = 820-1024 rows at 300-380 TFLOPS (peak ~430); PyTorch TunableOp (cuBLAS default + the top cuBLASLt heuristic
candidates, timed per exact GEMM shape) cut the per-forward linear time by 4-7 % at M ~ 1K and 1.5 % at M = 8192.
TunableOp keys on the exact (N, M, K, ld) signature and prompt lengths vary, so M has to be bucketed.

vLLM path (v0.33.0, line numbers of the pinned file): the Gemma 4 target is unquantized BF16, so every linear
(``QKVParallelLinear`` / ``RowParallelLinear`` / ``MergedColumnParallelLinear``) gets its own
``UnquantizedLinearMethod()`` (``LinearBase.__init__`` 292; ``self.prefix = prefix`` at 288).
``UnquantizedLinearMethod.__init__`` (170-176) stores ``self._gemm_impl = dispatch_unquantized_gemm(linear_backend)``,
which on CUDA with the default ``--linear-backend auto`` is ``default_unquantized_gemm`` = ``F.linear(x, weight,
bias)`` (layers/utils.py 83-88, 682-694). ``apply`` (232-242) ends in ``return self._gemm_impl(layer, x,
layer.weight, bias)`` (242). ``process_weights_after_loading`` (207-230) runs once per layer after the checkpoint is
loaded (model_loader/utils.py 139-170 calls it for every ``QuantizeMethodBase``), outside any torch.compile trace.

Edits (pure insertions; marker ``# g4bench:prefill_gemm_tune``):
  1. after ``logger = init_logger(__name__)`` (48): ``_g4_pgt()``: None unless G4_PREFILL_GEMM_TUNE=1 (cached per
     process); otherwise this module, loaded by path.
  2. first lines of ``UnquantizedLinearMethod.process_weights_after_loading`` (207-209): ``_g4_pgt().attach(self,
     layer)``. ``attach`` replaces ``self._gemm_impl`` of that one layer by a function that calls the opaque custom
     op ``torch.ops.g4pgt.linear(x, weight, bias)`` - only when the layer is a target layer (prefix without
     ``draft_model`` / ``vision`` / ``audio``; the MTP draft is built under ``draft_model.*``, gemma4_mtp.py 472-475),
     the weight is a 2-D BF16/FP16 CUDA tensor, and ``_gemm_impl`` is ``default_unquantized_gemm`` (a FlashInfer
     ``--linear-backend`` is left alone). ``apply`` itself is NOT edited: dynamo traces it and sees a plain function
     calling a custom op.
Unset env: ``_g4_pgt()`` is None, ``attach`` never runs, ``_gemm_impl`` stays upstream's: byte-for-byte behaviour.
With ``mtp_draft_fp8`` (lead config) the draft's linears have ``G4Fp8LinearMethod`` and never reach this code; without
it they are excluded by prefix.

The op (``torch.ops.g4pgt.linear``; fake impl -> empty ``x.shape[:-1] + (N,)``): torch.compile / Inductor treat it as
an opaque extern call, so the data-dependent choice below happens in eager Python inside the op, never on a symbolic
dimension (no recompiles, no graph breaks). With M = rows of x (flattened):
  * M <= ``G4_PREFILL_GEMM_MIN_M`` (default 512), not CUDA, or the shape not tuned: ``F.linear(x, w, b)`` exactly as
    upstream (decode / verify / CUDA-graph capture sizes; vLLM's captured sizes are <= 512 by default).
  * else bucket Mb = M rounded up to ``G4_PREFILL_GEMM_BUCKET`` (default 128). TunableOp is switched on ONLY around
    this one ``F.linear`` call (``torch.cuda.tunable.enable(True)`` ... ``enable(False)``), so no other GEMM in the
    process (draft, LM head, decode) is ever routed through TunableOp. Two modes (``G4_PREFILL_GEMM_MODE``):
    - ``share`` (default): the GEMM runs at the exact M. At warmup the bucket's tuned cuBLASLt algorithm is
      injected as the TunableOp result for every M in (Mb - BUCKET, Mb] (``read_file`` of a generated CSV), so any
      prompt length gets its bucket's algorithm with no copy and no wasted rows. Each bucket is verified first at
      its smallest M (the extent farthest from the tuned one) against the default cuBLAS result on a poisoned
      output buffer; a bucket that fails falls back to ``pad`` for its Ms. Why not pad by default: padding copies x
      ([M, K] read + [Mb, K] write) per linear - ~3.5 ms per forward at M ~ 1K (≈ the whole D-097 gain of ~4 ms)
      and ~25 ms at M ~ 7.4K (gain ~7 ms) - and D-097's tuned times show M = 820 cheaper than M = 1024 by 13 %.
    - ``pad``: x is padded with zero rows to Mb (``F.pad``), the tuned GEMM runs at Mb, the first M rows are
      returned (a contiguous leading view). Rows of a GEMM are independent: real rows only see the algorithm's
      reduction order. Bias is added per row by ``F.linear``, so it stays correct.
    Under CUDA-graph capture the op never tunes (a shape not yet tuned runs upstream ``F.linear``); tuned shapes may
    replay their tuned algorithm (TunableOp only does a host-side lookup; nothing is timed while capturing).

Warmup (where the tuning happens): lazily, on the FIRST op call per weight shape (N, K, dtype, bias) with
M > MIN_M outside stream capture. In Model Runner V2 that is the memory-profiling forward
(``GPUModelRunner.profile_run``, v1/worker/gpu/model_runner.py 1022-1039: ``_dummy_run(max_num_tokens=8192)``), which
runs before KV-cache allocation, CUDA-graph capture and serving; torch.compile traces with the fake impl, the compiled
graph then executes the real op, and the first layer of each shape tunes. Per shape: ``tuning_enable(True)``, one
``F.linear`` per bucket Mb in [MIN_M + BUCKET (rounded to a bucket) .. ceil(MAX_M / BUCKET) * BUCKET] on the first
Mb rows of the real activation (random rows if the call has fewer), ``tuning_enable(False)``; then the share-mode
injection and verification. ``MAX_M`` = ``scheduler_config.max_num_batched_tokens`` from the current vLLM config at
attach time, overridden by ``G4_PREFILL_GEMM_MAX_M`` (default 8192 if neither is reachable). TunableOp settings:
max tuning duration ``G4_PREFILL_GEMM_TUNE_MS`` (default 30 ms per candidate, TunableOp's own default), iterations
``G4_PREFILL_GEMM_TUNE_ITERS`` (default 100), rotating buffer 0 (no extra operand copies; bounds memory), cuBLASLt
candidates = TunableOp default (8, ``PYTORCH_TUNABLEOP_CUBLASLT_REQUESTED_ALGO_COUNT``). One INFO line per tuned
shape (bucket count, seconds, shared buckets, running totals). ``G4_PREFILL_GEMM_TUNE_FILE=<path>``: results are
read from it first (already tuned shapes are not re-timed; TunableOp validates the PyTorch/cuBLASLt/GPU versions)
and newly tuned ones are appended to it (TunableOp's realtime append); without it the results go to a temp file
(never the server's cwd). Injected share entries are never written to the file.

Warmup cost estimate (unmeasured): Gemma 4 12B has 6 distinct target linear shapes (qkv sliding 8192x3840, qkv
global 8704x3840, o 3840x4096 / 3840x8192, gate_up 30720x3840, down 3840x15360; kernels/gemm_bench.py) x 60 buckets
(640..8192) = 360 GEMM shapes; each times up to 9 candidates (Default + 8 cuBLASLt) for <= 30 ms or 100 iterations
-> <= ~0.3 s per GEMM shape, ~60-110 s per server start (once per process; ~seconds with a warm TUNE_FILE), inside
the profile run. Verification adds 2 GEMMs per bucket (negligible). Peak memory of the profile run should be
~unchanged (tuning reuses the real activation; each tuning output is freed before the layer's own output is
allocated) - unverified, a slightly smaller KV cache is possible.

TunableOp internals relied on (PyTorch 2.14.0, aten/src/ATen/cuda/tunable): ``TunableOp::operator()`` looks the
result up by (op signature, params signature); a solution name not registered for this op is rebuilt from its name
(``RegisterOpForResult`` -> ``CublasltMatmulOp``), else Default. ``CublasltMatmulOp::Call`` runs
``cublasLtMatmulAlgoCheck`` first and returns FAIL if the algorithm does not support the problem - and
``gemm_tunable`` (CUDABlas.cpp ~1389) IGNORES that status (the output stays unwritten). Hence the share-mode
verification at each bucket's smallest M with a NaN-poisoned output block. Within a bucket only M (cuBLAS's n)
shrinks; lda/ldb/ldc and pointer alignment are unchanged and split-K workspace needs shrink with M, so an algorithm
valid at Mb is expected to be valid below it; only one M per bucket is actually checked.

Risks / unverified (CPU-only authoring; nothing here ran on a GPU inside vLLM):
  * Speed: whether the tuned algorithms at exact M (share) beat cuBLAS's per-M default as much as D-097's bench at
    the bucket sizes; per-call host overhead (custom-op dispatch + two TunableOp toggles + signature lookup, a few us
    x ~192 linears per forward; hidden behind GPU time in prefill). Inductor can no longer fuse anything into the
    mm extern call (it was an extern kernel already).
  * Warmup time (~1-2 min estimate) inside the profile run; the D-097 bench tuned with 400 ms/candidate.
  * Share-mode correctness relies on the per-bucket check at one M; pad mode has no such assumption.
  * The vLLM AOT compile cache does not key on this env: run with ``VLLM_DISABLE_COMPILE_CACHE=1`` (the lead config
    sets it) or a cached graph without the op is loaded and the patch is silently inactive.
  * Biased layers (none in Gemma 4) take pad mode only (``F.linear`` with a bias may use the GemmAndBias path).
  * ``VLLM_BATCH_INVARIANT`` bypasses ``_gemm_impl`` in ``apply`` (upstream), so the patch is inactive there.
"""

from __future__ import annotations

import logging
import os
import pathlib
import re
import tempfile
import time
from typing import NamedTuple

NAME = "prefill_gemm_tune"
MODULE = "vllm"
RELPATH = "model_executor/layers/linear.py"  # relative to the vllm package directory
MARKER = "# g4bench:prefill_gemm_tune"
ENV = "G4_PREFILL_GEMM_TUNE"
ENV_MODE = "G4_PREFILL_GEMM_MODE"
ENV_MIN_M = "G4_PREFILL_GEMM_MIN_M"
ENV_BUCKET = "G4_PREFILL_GEMM_BUCKET"
ENV_MAX_M = "G4_PREFILL_GEMM_MAX_M"
ENV_TUNE_MS = "G4_PREFILL_GEMM_TUNE_MS"
ENV_TUNE_ITERS = "G4_PREFILL_GEMM_TUNE_ITERS"
ENV_TUNE_FILE = "G4_PREFILL_GEMM_TUNE_FILE"
ENVS = (ENV, ENV_MODE, ENV_MIN_M, ENV_BUCKET, ENV_MAX_M, ENV_TUNE_MS, ENV_TUNE_ITERS, ENV_TUNE_FILE)
MODES = ("share", "pad")
DEFAULT_MAX_M = 8192
SKIP_PARTS = ("draft_model", "vision", "audio")   # target layers only (MTP draft: draft_model.*)
OP_NAMESPACE = "g4pgt"
OP_NAME = "linear"
VERIFY_TOL = 0.02          # |tuned - default| <= tol * max|default| (+ finiteness) at a bucket's smallest M
RUNTIME_PATH = str(pathlib.Path(__file__).resolve())

# --------------------------------------------------------------------------------------------------- text patch
LOGGER_ANCHOR = "logger = init_logger(__name__)\n"
HELPER_TEMPLATE = """\

{marker} (g4inference-optimization-lab image patch): when {env}=1,
# the target's prefill-sized BF16 linears run TunableOp-tuned GEMMs (M bucketed). Unset: upstream.
_G4_PGT_RUNTIME = {runtime!r}
_G4_PGT_MOD = None


def _g4_pgt():
    # The runtime module, or None unless {env}=1 (read once per process; nothing imported).
    global _G4_PGT_MOD
    if _G4_PGT_MOD is None:
        import os

        if os.environ.get("{env}", "").strip() != "1":
            _G4_PGT_MOD = False
        else:
            import importlib.util
            import sys

            name = "g4patch_runtime_{name}"
            mod = sys.modules.get(name)
            if mod is None:
                spec = importlib.util.spec_from_file_location(name, _G4_PGT_RUNTIME)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[name] = mod
                spec.loader.exec_module(mod)
            _G4_PGT_MOD = mod
    return _G4_PGT_MOD or None
"""

PWAL_ANCHOR = """\
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if current_platform.is_cpu():
            # MLA's kv_b_proj (see `_cpu_skip_gemm_dispatch`): not
"""
PWAL_NEW = f"""\
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if _g4_pgt() is not None:  {MARKER}
            _g4_pgt().attach(self, layer)
        if current_platform.is_cpu():
            # MLA's kv_b_proj (see `_cpu_skip_gemm_dispatch`): not
"""


def edits(runtime_path: str = RUNTIME_PATH) -> tuple[tuple[str, str], ...]:
    """(anchor, replacement) pairs; anchors occur exactly once in the unpatched file and replacements keep them."""
    helper = HELPER_TEMPLATE.format(marker=MARKER, env=ENV, runtime=runtime_path, name=NAME)
    return ((LOGGER_ANCHOR, LOGGER_ANCHOR + helper), (PWAL_ANCHOR, PWAL_NEW))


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
torch = F = None
if __name__ != "g4patch_" + NAME:
    try:
        import torch
        import torch.nn.functional as F
    except Exception:  # noqa: BLE001
        torch = F = None

logger = logging.getLogger("vllm.g4patch." + NAME)
_LOGGED: set = set()


def _once(level: int, key, msg: str, *args) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.log(level, msg, *args)


# ----------------------------------------------------------------------------------------------- pure helpers
class Config(NamedTuple):
    mode: str
    min_m: int
    bucket: int
    max_m: int | None      # None: take max_num_batched_tokens from the vLLM config (else DEFAULT_MAX_M)
    tune_ms: int
    tune_iters: int
    tune_file: str | None


def _int(environ, key: str, default: int | None, lo: int) -> int | None:
    raw = (environ.get(key) or "").strip()
    if not raw:
        return default
    try:
        v = int(raw)
    except ValueError:
        raise ValueError(f"{NAME}: {key}={raw!r} is not an integer") from None
    if v < lo:
        raise ValueError(f"{NAME}: {key}={v} must be >= {lo}")
    return v


def config_from_env(environ=None) -> Config:
    """Parse the G4_PREFILL_GEMM_* knobs. Invalid values raise (a requested patch never silently degrades)."""
    environ = os.environ if environ is None else environ
    mode = (environ.get(ENV_MODE) or "share").strip().lower()
    if mode not in MODES:
        raise ValueError(f"{NAME}: {ENV_MODE}={mode!r}; expected one of {MODES}")
    return Config(
        mode=mode,
        min_m=_int(environ, ENV_MIN_M, 512, 0),
        bucket=_int(environ, ENV_BUCKET, 128, 1),
        max_m=_int(environ, ENV_MAX_M, None, 1),
        tune_ms=_int(environ, ENV_TUNE_MS, 30, 1),
        tune_iters=_int(environ, ENV_TUNE_ITERS, 100, 1),
        tune_file=(environ.get(ENV_TUNE_FILE) or "").strip() or None,
    )


def bucket_of(m: int, bucket: int) -> int:
    """M rounded up to a multiple of ``bucket``."""
    return -(-m // bucket) * bucket


def bucket_list(min_m: int, bucket: int, max_m: int) -> list[int]:
    """Every bucket a call with min_m < M <= max_m can map to: multiples of ``bucket`` in (min_m, ceil(max_m)]."""
    first = (min_m // bucket + 1) * bucket
    last = bucket_of(max_m, bucket)
    return list(range(first, last + 1, bucket))


def bucket_rows(mb: int, bucket: int, min_m: int) -> range:
    """The Ms that map to bucket ``mb`` and take the tuned path: max(mb - bucket, min_m) < M <= mb."""
    return range(max(mb - bucket, min_m) + 1, mb + 1)


_PARAMS_RE = re.compile(r"^tn_(\d+)_(\d+)_(\d+)_(.+)$")
_OP_RE = re.compile(r"^GemmTunableOp_[A-Za-z0-9]+_TN$")


def bucket_results(results, n: int, k: int, buckets) -> dict[int, tuple[str, str, str, float]]:
    """TunableOp results (op_sig, params_sig, solution, ms) of the plain TN GEMM [N, K] at the bucket Ms.

    ``params_sig`` of ``F.linear(x[M, K], W[N, K])`` is ``tn_{N}_{M}_{K}_ld_{K}_{K}_{N}`` (cuBLAS column-major: m = N,
    n = M); returns {Mb: (op_sig, ld_suffix, solution, ms)}.
    """
    want = set(buckets)
    out: dict[int, tuple[str, str, str, float]] = {}
    for row in results:
        op_sig, params_sig, solution, ms = row[0], row[1], row[2], row[3]
        if not _OP_RE.match(op_sig):
            continue
        m = _PARAMS_RE.match(params_sig)
        if not m or int(m.group(1)) != n or int(m.group(3)) != k:
            continue
        mb = int(m.group(2))
        if mb in want:
            out[mb] = (op_sig, m.group(4), solution, float(ms))
    return out


def share_lines(n: int, k: int, entries: dict, bucket: int, min_m: int, only_rows=None) -> list[str]:
    """CSV result lines giving every M of each bucket (except Mb itself, already tuned) the bucket's solution.

    ``only_rows``: {Mb: iterable of Ms} restricts the Ms (verification first injects one M per bucket). Buckets whose
    best solution is ``Default`` are skipped (a lookup miss runs Default anyway)."""
    lines = []
    for mb in sorted(entries):
        op_sig, suffix, solution, ms = entries[mb]
        if solution == "Default":
            continue
        rows = only_rows.get(mb, ()) if only_rows is not None else bucket_rows(mb, bucket, min_m)
        for m in rows:
            if m != mb:
                lines.append(f"{op_sig},tn_{n}_{m}_{k}_{suffix},{solution},{ms}")
    return lines


def validator_lines(validators) -> list[str]:
    """``Validator,KEY,VALUE`` lines from ``torch.cuda.tunable.get_validators()`` ((key, value) pairs or a dict)."""
    items = validators.items() if hasattr(validators, "items") else validators
    return [f"Validator,{k},{v}" for k, v in items]


def padded_linear(x2, weight, bias, mb: int, linear=None):
    """Pad x2 [M, K] with zero rows to [mb, K], run the linear, return the first M rows (a contiguous view)."""
    linear = linear or F.linear
    m = x2.shape[0]
    if mb == m:
        return linear(x2, weight, bias)
    xp = F.pad(x2, (0, 0, 0, mb - m))
    return linear(xp, weight, bias)[:m]


def fake_linear(x, weight, bias=None):
    """Shape/dtype-only impl (FakeTensor / meta): ``x.shape[:-1] + (N,)`` in x.dtype."""
    return x.new_empty(tuple(x.shape[:-1]) + (weight.shape[0],))


# ----------------------------------------------------------------------------------------------- runtime state
class _Shape:
    __slots__ = ("key", "buckets", "max_bucket", "tuned", "shared", "failed")

    def __init__(self, key, buckets):
        self.key = key
        self.buckets = buckets
        self.max_bucket = buckets[-1] if buckets else 0
        self.tuned = False
        self.shared: set[int] = set()
        self.failed = False


_CFG: Config | None = None
_MAX_M: int | None = None
_SHAPES: dict = {}
_ATTACHED = 0
_TUNED_SHAPES = 0
_TUNE_SECONDS = 0.0
_TUN_READY = False
_OP = None


def _cfg() -> Config:
    global _CFG
    if _CFG is None:
        _CFG = config_from_env()
    return _CFG


def _resolve_max_m(cfg: Config) -> int:
    if cfg.max_m is not None:
        return cfg.max_m
    try:
        from vllm.config import get_current_vllm_config_or_none

        vc = get_current_vllm_config_or_none()
        v = int(vc.scheduler_config.max_num_batched_tokens) if vc is not None else 0
        if v > 0:
            return v
    except Exception:  # noqa: BLE001
        pass
    return DEFAULT_MAX_M


def get_op():
    """``torch.ops.g4pgt.linear(x, weight, bias)``; registered once per process."""
    global _OP
    if _OP is not None:
        return _OP
    ns = getattr(torch.ops, OP_NAMESPACE)
    if hasattr(ns, OP_NAME):
        _OP = getattr(ns, OP_NAME)
        return _OP

    @torch.library.custom_op(f"{OP_NAMESPACE}::{OP_NAME}", mutates_args=(),
                             schema="(Tensor x, Tensor weight, Tensor? bias) -> Tensor")
    def _linear(x, weight, bias):
        return linear_impl(x, weight, bias)

    _linear.register_fake(fake_linear)
    _OP = getattr(ns, OP_NAME)
    return _OP


def attach(method, layer) -> bool:
    """Route this layer's unquantized GEMM through ``torch.ops.g4pgt.linear`` (target BF16/FP16 layers only)."""
    global _MAX_M, _ATTACHED
    if getattr(method, "_g4_pgt", False) or torch is None:
        return False
    prefix = str(getattr(layer, "prefix", "") or "")
    if any(p in prefix for p in SKIP_PARTS):
        return False
    w = getattr(layer, "weight", None)
    if w is None or not getattr(w, "is_cuda", False) or w.dim() != 2 or w.dtype not in (torch.bfloat16,
                                                                                           torch.float16):
        return False
    impl = getattr(method, "_gemm_impl", None)
    if getattr(impl, "__name__", "") != "default_unquantized_gemm":
        _once(logging.WARNING, ("backend", getattr(impl, "__name__", repr(impl))),
              "%s: unquantized GEMM backend %r is not F.linear; layers left upstream", NAME, impl)
        return False
    cfg = _cfg()
    if _MAX_M is None:
        _MAX_M = _resolve_max_m(cfg)
    op = get_op()

    def _g4_pgt_gemm(layer, x, weight, bias=None):
        return op(x, weight, bias)

    method._gemm_impl = _g4_pgt_gemm
    method._g4_pgt = True
    _ATTACHED += 1
    _once(logging.INFO, "attach",
          "%s: target linears -> torch.ops.%s.%s (mode %s, M > %d bucketed by %d up to %d; tuning on first "
          "prefill-sized call per shape)", NAME, OP_NAMESPACE, OP_NAME, cfg.mode, cfg.min_m, cfg.bucket, _MAX_M)
    return True


def _tun():
    return torch.cuda.tunable


def _setup_tunable(cfg: Config) -> None:
    global _TUN_READY
    if _TUN_READY:
        return
    tun = _tun()
    tun.enable(False)
    tun.tuning_enable(False)
    path = cfg.tune_file or os.path.join(tempfile.gettempdir(), f"g4pgt_tunableop_{os.getpid()}.csv")
    tun.set_filename(path, False)   # realtime append target; never the server's cwd
    tun.set_max_tuning_duration(cfg.tune_ms)
    tun.set_max_tuning_iterations(cfg.tune_iters)
    tun.set_rotating_buffer_size(0)
    if cfg.tune_file and os.path.exists(cfg.tune_file):
        ok = tun.read_file(cfg.tune_file)
        logger.info("%s: read TunableOp results from %s (%s)", NAME, cfg.tune_file, "ok" if ok else "rejected")
    _TUN_READY = True


def _tuned_linear(x2, weight, bias):
    tun = _tun()
    tun.enable(True)
    try:
        return F.linear(x2, weight, bias)
    finally:
        tun.enable(False)


def _inject(lines: list[str]) -> bool:
    if not lines:
        return True
    tun = _tun()
    fd, path = tempfile.mkstemp(prefix="g4pgt_share_", suffix=".csv")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("\n".join(validator_lines(tun.get_validators()) + lines) + "\n")
        return bool(tun.read_file(path))
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _tune_shape(st: _Shape, x2, weight, bias, cfg: Config) -> None:
    global _TUNED_SHAPES, _TUNE_SECONDS
    t0 = time.perf_counter()
    n, k = weight.shape
    _setup_tunable(cfg)
    tun = _tun()
    src = x2
    if src.shape[0] < st.max_bucket:
        src = torch.randn(st.max_bucket, k, dtype=x2.dtype, device=x2.device)
    tun.enable(True)
    tun.tuning_enable(True)
    try:
        for mb in st.buckets:
            F.linear(src[:mb], weight, bias)
        torch.cuda.synchronize()
    finally:
        tun.tuning_enable(False)
        tun.enable(False)
    st.tuned = True
    n_shared = 0
    if cfg.mode == "share" and bias is None:
        entries = bucket_results(tun.get_results(), n, k, st.buckets)
        probe = {mb: (max(mb - cfg.bucket, cfg.min_m) + 1,) for mb in entries}
        # Buckets whose winner is Default need nothing injected: a lookup miss runs Default.
        default_ok = {mb for mb, e in entries.items() if e[2] == "Default"}
        check = [mb for mb in sorted(entries) if mb not in default_ok and probe[mb][0] < mb]
        if _inject(share_lines(n, k, entries, cfg.bucket, cfg.min_m, only_rows=probe)):
            errs = []
            for mb in check:
                xs = src[: probe[mb][0]]
                ref = F.linear(xs, weight)
                poison = torch.full_like(ref, float("nan"))
                del poison   # the tuned call's output most likely reuses this NaN block: an unwritten output fails
                y = _tuned_linear(xs, weight, None)
                scale = ref.abs().amax().float().clamp_min(1e-6)
                err = (y.float() - ref.float()).abs().amax() / scale
                errs.append(torch.where(torch.isfinite(err), err, torch.full_like(err, float("inf"))))
            vals = torch.stack(errs).tolist() if errs else []
            good = {mb for mb, e in zip(check, vals) if e <= VERIFY_TOL}
            bad = [mb for mb, e in zip(check, vals) if e > VERIFY_TOL]
            if bad:
                logger.warning("%s: %dx%d share check failed for buckets %s (pad mode for their Ms)", NAME, n, k, bad)
            rest = {mb: [m for m in bucket_rows(mb, cfg.bucket, cfg.min_m) if m != probe[mb][0]] for mb in good}
            missing = set(st.buckets) - set(entries)   # no recorded result: a lookup miss runs Default (= upstream)
            if _inject(share_lines(n, k, {mb: entries[mb] for mb in good}, cfg.bucket, cfg.min_m, only_rows=rest)):
                st.shared = good | default_ok | missing
            n_shared = len(st.shared)
        else:
            logger.warning("%s: TunableOp rejected the share entries for %dx%d (pad mode)", NAME, n, k)
    dt = time.perf_counter() - t0
    _TUNED_SHAPES += 1
    _TUNE_SECONDS += dt
    logger.info("%s: tuned %dx%d %s for %d buckets (M %d..%d) in %.1f s; share buckets %d/%d; total %d shapes, "
                "%.1f s", NAME, n, k, str(weight.dtype).replace("torch.", ""), len(st.buckets), st.buckets[0],
                st.max_bucket, dt, n_shared, len(st.buckets), _TUNED_SHAPES, _TUNE_SECONDS)


def _shape_for(weight, bias, x2, cfg: Config, capturing: bool) -> _Shape | None:
    key = (tuple(weight.shape), weight.dtype, bias is not None, weight.device)
    st = _SHAPES.get(key)
    if st is None:
        if capturing:
            return None     # never tune inside a CUDA-graph capture
        st = _SHAPES[key] = _Shape(key, bucket_list(cfg.min_m, cfg.bucket, _MAX_M or DEFAULT_MAX_M))
        if not st.buckets:
            st.failed = True
            return None
        try:
            _tune_shape(st, x2, weight, bias, cfg)
        except Exception as e:  # noqa: BLE001 - tuning is an optimisation: fall back to upstream for this shape
            st.failed = True
            try:
                _tun().tuning_enable(False)
                _tun().enable(False)
            except Exception:  # noqa: BLE001
                pass
            logger.warning("%s: tuning %s failed (%r); this shape stays upstream", NAME, key[:3], e)
    return None if st.failed or not st.tuned else st


def _on_cuda(x) -> bool:
    return bool(x.is_cuda)


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 - CPU-only builds
        return False


def linear_impl(x, weight, bias=None):
    """The op's eager body: upstream ``F.linear`` unless M > MIN_M on a tuned CUDA shape (see module docstring)."""
    cfg = _cfg()
    k = x.shape[-1]
    m = x.numel() // k if k else 0
    if m <= cfg.min_m or not _on_cuda(x):
        return F.linear(x, weight, bias)
    capturing = _capturing()
    x2 = x.reshape(m, k)
    st = _shape_for(weight, bias, x2, cfg, capturing)
    if st is None:
        return F.linear(x, weight, bias)
    mb = bucket_of(m, cfg.bucket)
    if mb > st.max_bucket:
        return F.linear(x, weight, bias)
    if mb == m or mb in st.shared:
        y = _tuned_linear(x2, weight, bias)
    else:
        y = padded_linear(x2, weight, bias, mb, linear=_tuned_linear)
    return y.reshape(tuple(x.shape[:-1]) + (weight.shape[0],))


def summary() -> dict:
    """Process-level counters (tests / debugging)."""
    return {"attached": _ATTACHED, "tuned_shapes": _TUNED_SHAPES, "tune_seconds": round(_TUNE_SECONDS, 2),
            "max_m": _MAX_M, "shapes": {str(k[:3]): sorted(v.shared) for k, v in _SHAPES.items()}}

