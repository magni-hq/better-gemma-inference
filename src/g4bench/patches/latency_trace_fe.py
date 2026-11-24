"""Image patch ``latency_trace_fe`` (measurement only): API-server half of ``latency_trace`` (see there)."""

from __future__ import annotations

import importlib.util
import pathlib

_PATH = pathlib.Path(__file__).resolve().with_name("latency_trace.py")
_spec = importlib.util.spec_from_file_location("g4patch_latency_trace_base", _PATH)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

NAME = "latency_trace_fe"
MODULE = "vllm"
RELPATH = "v1/engine/async_llm.py"
MARKER, ENV, PatchError = _base.MARKER, _base.ENV, _base.PatchError
RUNTIME_PATH = str(_PATH)
ANCHOR = "        # Ensure we can serialize custom transformer configs\n"


def patch_text(src: str, runtime_path: str = RUNTIME_PATH) -> tuple[str, bool]:
    """Return (patched source, changed). Idempotent; raises PatchError on any anchor mismatch."""
    return _base.apply_hook(src, ANCHOR, "frontend", runtime_path)
