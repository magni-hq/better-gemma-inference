"""Capture environment and hardware metadata for every run.

Everything is best-effort: missing tools produce ``None`` plus an entry in
``_errors`` rather than an exception, so CPU-only runs still record what they can.
No environment variable *values* are captured except an explicit allowlist, so
secrets cannot leak into results.
"""

from __future__ import annotations

import datetime as _dt
import os
import platform
import shutil
import subprocess
import sys
from typing import Any

from .paths import REPO

ENV_ALLOWLIST = (
    "CUDA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES", "VLLM_USE_V1", "VLLM_ATTENTION_BACKEND",
    "SGLANG_VERSION", "HF_HUB_OFFLINE", "MODAL_REGION", "MODAL_CLOUD_PROVIDER", "MODAL_TASK_ID",
    "G4_IMAGE_PATCHES", "G4_IMAGE_PIP", "G4_SPLITK_T_FULL", "G4_SPLITK_T_SLIDING", "G4_DRAFT_HEAD_Q",
    "G4_DRAFT_HEAD_K",  # build-time engine patches baked into the image (src/g4bench/patches)
    "G4_DRAFT_PREFILL_LAST", "G4_PREFILL_ATTN", "G4_CUBLAS", "G4_CUBLAS_SIDE",  # D-061 gates / side cuBLAS
    "G4_MAX_3D_QLEN", "G4_PREFILL_ATTN_MIN_Q",  # D-079
    "G4_DRAFT_W8A16_MAX_M", "G4_DRAFT_ATTN_WINDOW",  # D-089, D-093
    "G4_DRAFT_FP8", "G4_DRAFT_FUSED_MLP",  # mtp_draft_fp8: FP8 weights for the MTP draft linears; fused MLP
    "G4_PREFILL_GEMM_TUNE", "G4_PREFILL_GEMM_MODE", "G4_PREFILL_GEMM_MIN_M", "G4_PREFILL_GEMM_BUCKET",  # D-097:
    "G4_PREFILL_GEMM_MAX_M", "G4_PREFILL_GEMM_TUNE_MS", "G4_PREFILL_GEMM_TUNE_ITERS",  # prefill_gemm_tune
    "G4_PREFILL_GEMM_TUNE_FILE",
    "G4_ADAPT_VERIFY",  # adaptive_verify: confidence-ranked verification rules
    "G4_SPEC_STATS", "G4_SPEC_STATS_EVERY", "G4_SPEC_STATS_TRACE",  # spec_stats: acceptance / draft-candidate statistics (measurement)
    "G4_STAGGER_FINISH", "G4_STAGGER_FINISH_LOG_EVERY", "G4_STAGGER_FINISH_MIN_KEEP",  # D-101 closed-loop
    "G4_STAGGER_FINISH_MAX_DEPTH", "G4_STAGGER_FINISH_RANKED",
    "G4_STAGGER_FINISH_RANKED_MIN_PROMPT",  # stagger_finish (benchmark-specific)
    "G4_ADMIT_WAIT_MS", "G4_ADMIT_WAIT_MAX_RUNNING", "G4_ADMIT_WAIT_LOG_EVERY",  # admit_wait (D-126, closed-loop)
    "G4_TREE_DEPTHS", "G4_TREE_ADAPT", "G4_TREE_ADAPT_ALPHA", "G4_TREE_ADAPT_INIT", "G4_TREE_ADAPT_LOG", "G4_TREE_ADAPT_TAIL",  # D-149
    "G4_LAST_LAYER_TAIL",  # last_layer_tail (D-159)
    "G4_SPLIT_PREFILL",  # split_prefill: prompt in its own step up to this load (D-147)
    "G4_PREFILL_CAP", "G4_PREFILL_CAP_MAX_LOAD",  # prefill_cap: max new requests per scheduler step (D-128)
    "G4_TREE_TVA", "G4_TVA_CHAIN", "G4_TVA_CHAIN_MIN_REQS", "G4_TVA_CHAIN_MAX_Q",  # tree_spec: tva attention
    "G4_TVA_VARIANT_GLOBAL", "G4_TVA_VARIANT_SLIDING", "G4_TVA_SPLITS_GLOBAL", "G4_TVA_SPLITS_SLIDING",
    "G4_PFA_REST_TVA", "G4_PFA_REST_TVA_MIN_REQS", "G4_PFA_REST_TVA_MAX_Q",  # prefill_attn_g4: mixed-step rest on tva
    "G4_FUSED_MLP", "G4_FUSED_MLP_MIN_M", "G4_FUSED_MLP_TILE", "G4_FUSED_MLP_ROUND",  # fused_mlp (D-136)
    "G4_FUSED_MLP_SMALL",  # fused_mlp verify-size band
    "G4_FUSED_MLP_PP",  # fused_mlp: epilogue-tuned kernel at >= 3072 rows (fused_gemm_pp.py)
    "G4_FUSED_MLP_MT",  # fused_mlp: M-dependent gate_up tile table below 3072 rows
    "G4_PREFILL_DENSE", "G4_PREFILL_DENSE_MIN_M", "G4_PREFILL_DENSE_MAX_M", "G4_PREFILL_DENSE_TILE",  # prefill_dense: CuTe qkv / o / down
    "G4_STEP_TIMING", "G4_STEP_TIMING_EVERY",  # step_timing: per-step GPU busy / idle / host time (measurement)
    "G4_DRAFT_KV_FP8", "G4_DRAFT_KV_FP8_MIN_REQS", "G4_DRAFT_ATTN_FP8",  # draft_kv_fp8 (+ draft_attn_fp8_rt)
    "G4_VERIFY_HEAD_LUT", "G4_VERIFY_HEAD_Q", "G4_VERIFY_HEAD_Q_MAX_M", "G4_VERIFY_HEAD_STATS",  # verify_head
    "G4_CORE_INLINE_SEND", "G4_RENDER_INLINE_CHARS", "G4_FRONTEND_SPIN_MS",
    "G4_OUTPUT_SPIN", "G4_ROUTE_FIRST",  # host-latency patches (D-146)
    "G4_LATENCY_TRACE",  # latency_trace: finish -> next arrival timeline (measurement)
    "G4_LATE_SCHED_MAX_MS", "G4_LATE_SCHED_MIN_RUNNING", "G4_LATE_SCHED_LOG_EVERY",
    "G4_LATE_SCHED_POLL_US", "G4_LATE_SCHED_BACKOFF_MS",  # late_sched: late binding
)

NVSMI_FIELDS = (
    "name,uuid,pci.bus_id,driver_version,memory.total,power.limit,power.default_limit,power.max_limit,"
    "clocks.max.sm,clocks.max.memory,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current,"
    "temperature.gpu,persistence_mode,compute_mode,ecc.mode.current,vbios_version"
)


def _run(cmd: list[str], timeout: float = 30) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, repr(e)


def gpu_info() -> tuple[list[dict[str, str]], str | None]:
    if not shutil.which("nvidia-smi"):
        return [], "nvidia-smi not found"
    rc, out = _run(["nvidia-smi", f"--query-gpu={NVSMI_FIELDS}", "--format=csv,noheader,nounits"])
    if rc != 0:
        return [], out.strip()[:500]
    keys = NVSMI_FIELDS.split(",")
    gpus = []
    for line in out.strip().splitlines():
        vals = [v.strip() for v in line.split(",")]
        gpus.append(dict(zip(keys, vals)))
    return gpus, None


def hardware_class(gpus: list[dict[str, str]]) -> str:
    """Coarse class used for grouping, e.g. 'RTX-PRO-6000x1' or 'cpu'."""
    if not gpus:
        return "cpu"
    name = gpus[0].get("name", "unknown")
    tag = name.replace("NVIDIA ", "").replace(" Blackwell", "").replace(" Server Edition", "-SE")
    tag = tag.replace(" Workstation Edition", "-WS").replace(" Max-Q", "-MaxQ").replace(" ", "-")
    return f"{tag}x{len(gpus)}"


def is_exact_hardware(gpus: list[dict[str, str]]) -> bool:
    """Article hardware: exactly one RTX PRO 6000 Blackwell with ~96 GB."""
    if len(gpus) != 1:
        return False
    g = gpus[0]
    try:
        mem_mib = float(g.get("memory.total", "0"))
    except ValueError:
        mem_mib = 0.0
    return "RTX PRO 6000" in g.get("name", "") and mem_mib > 90_000


def git_info() -> dict[str, Any]:
    rc, sha = _run(["git", "-C", str(REPO), "rev-parse", "HEAD"])
    rc2, st = _run(["git", "-C", str(REPO), "status", "--porcelain"])
    if rc != 0 and os.environ.get("G4_CODE_SHA", "unknown") != "unknown":
        # Inside Modal the repo is uploaded without .git; the launcher passes "<sha>[-dirty]" instead.
        env_sha = os.environ["G4_CODE_SHA"]
        return {"sha": env_sha.removesuffix("-dirty"), "dirty": env_sha.endswith("-dirty"), "source": "G4_CODE_SHA"}
    if rc == 0:
        return {"sha": sha.strip(), "dirty": bool(st.strip()) if rc2 == 0 else None, "source": "git"}
    # Never silent: say why there is no sha (G4_CODE_SHA unset/unknown means the launcher did not pass it).
    return {"sha": None, "dirty": None, "source": None,
            "error": f"git rev-parse failed ({sha.strip()[:200]}); G4_CODE_SHA={os.environ.get('G4_CODE_SHA')!r}"}


def pip_versions(pkgs: tuple[str, ...] = ("vllm", "sglang", "torch", "transformers", "flashinfer-python",
                                          "flash-attn", "triton", "sgl-kernel", "numpy", "aiohttp")) -> dict[str, str | None]:
    from importlib import metadata as md

    out: dict[str, str | None] = {}
    for p in pkgs:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def capture(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    gpus, gpu_err = gpu_info()
    errors = {}
    if gpu_err:
        errors["gpu"] = gpu_err
    rc, cuda = _run(["nvcc", "--version"]) if shutil.which("nvcc") else (-1, "")
    meta: dict[str, Any] = {
        "captured_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "host": {"platform": platform.platform(), "machine": platform.machine(),
                 "python": sys.version.split()[0], "cpu_count": os.cpu_count(),
                 "cpu_model": _cpu_model(), "mem_total_kib": _mem_total_kib()},
        "gpus": gpus,
        "hardware_class": hardware_class(gpus),
        "exact_hardware": is_exact_hardware(gpus),
        "nvcc": cuda.strip().splitlines()[-1] if rc == 0 and cuda.strip() else None,
        "packages": pip_versions(),
        "git": git_info(),
        "env": {k: os.environ.get(k) for k in ENV_ALLOWLIST if k in os.environ},
        "_errors": errors,
    }
    if extra:
        meta.update(extra)
    return meta


def _cpu_model() -> str | None:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def _mem_total_kib() -> int | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return int(line.split()[1])
    except OSError:
        pass
    return None
