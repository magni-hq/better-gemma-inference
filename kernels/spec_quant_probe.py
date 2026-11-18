"""How can the MTP draft be quantized in vLLM 0.33.0? (no model load; prints source excerpts)

V2-2 (D-077): the draft's precision changes only acceptance, never target output. Lists SpeculativeConfig fields and
the code paths that read `quantization` / `draft_lm_head_quantization` for the draft, and whether online FP8 works
on an unquantized checkpoint.
"""
import dataclasses
import pathlib
import re

import vllm
from vllm.config import SpeculativeConfig

root = pathlib.Path(vllm.__file__).parent
print("vllm", vllm.__version__)
for f in dataclasses.fields(SpeculativeConfig):
    print("FIELD", f.name, "=", repr(f.default)[:80])
pat = re.compile(r"draft_lm_head_quantization|draft_model_config.*quant|quantization=self\.quantization|"
                 r"is_checkpoint_fp8_serialized|activation_scheme")
for p in sorted(root.rglob("*.py")):
    rel = p.relative_to(root).as_posix()
    if not any(k in rel for k in ("speculative", "spec_decode", "config/", "fp8.py", "gemma4", "worker/gpu")):
        continue
    lines = p.read_text(errors="ignore").splitlines()
    for i, line in enumerate(lines):
        if pat.search(line):
            ctx = " | ".join(s.strip() for s in lines[max(0, i - 2): i + 3])
            print(f"{rel}:{i + 1}: {ctx[:400]}")
