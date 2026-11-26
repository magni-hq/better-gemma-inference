"""Kernel lab shim: split-K FP8-KV decode attention for the MTP draft ("dfa").

The kernels live in ONE place, the patch runtime ``src/g4bench/patches/draft_attn_fp8_rt.py`` (read its docstring),
which serving loads by path (draft_kv_fp8, G4_DRAFT_ATTN_FP8=1). This module loads that file and re-exports it so the
lab scripts (kernels/draft_attn_fp8_bench.py, kernels/draft_attn_fp8_patch_check.py) test exactly the served code.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

_RT = pathlib.Path(__file__).resolve().parents[1] / "src" / "g4bench" / "patches" / "draft_attn_fp8_rt.py"
if "g4_draft_attn_fp8_rt" in sys.modules:
    _mod = sys.modules["g4_draft_attn_fp8_rt"]
else:
    _spec = importlib.util.spec_from_file_location("g4_draft_attn_fp8_rt", _RT)
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["g4_draft_attn_fp8_rt"] = _mod
    _spec.loader.exec_module(_mod)

globals().update({k: v for k, v in vars(_mod).items() if not k.startswith("__")})
