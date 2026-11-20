"""Environment probe for the draft self-distillation jobs (run via ``g4bench modal script``)."""

import importlib
import inspect
import json
import os
import sys

out = {"python": sys.version.split()[0]}
for m in ("torch", "transformers", "vllm", "pyarrow", "pandas", "datasets", "safetensors", "huggingface_hub", "modal"):
    try:
        out[m] = getattr(importlib.import_module(m), "__version__", "?")
    except Exception as e:  # noqa: BLE001
        out[m] = f"missing: {e!r}"[:120]
import torch

out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
try:
    from transformers.models.gemma4 import modeling_gemma4 as mg

    src = inspect.getsource(mg)
    out["hf_return_shared_kv_states"] = "return_shared_kv_states" in src
    out["hf_kv_sharing_modes"] = "kv_sharing_modes" in src
    out["hf_store_full_length_kv"] = "store_full_length_kv" in src
    out["hf_attn_has_cache_kw"] = "cache: Cache" in src
    import transformers.models.gemma4_unified_assistant as ga  # noqa: F401
    out["hf_unified_assistant"] = True
except Exception as e:  # noqa: BLE001
    out["hf_err"] = repr(e)[:300]
from huggingface_hub import snapshot_download

for repo, rev in (("google/gemma-4-12B-it-assistant", "3b0b0a4a3b31b5556516329227fb55f275c23c9f"),
                  ("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d")):
    try:
        p = snapshot_download(repo, revision=rev, local_files_only=True)
        out[repo] = sorted(os.listdir(p))
    except Exception as e:  # noqa: BLE001
        out[repo] = repr(e)[:200]
try:
    from safetensors import safe_open

    p = snapshot_download("google/gemma-4-12B-it-assistant", revision="3b0b0a4a3b31b5556516329227fb55f275c23c9f",
                          local_files_only=True)
    with safe_open(os.path.join(p, "model.safetensors"), "pt") as f:
        out["draft_keys"] = {k: list(f.get_slice(k).get_shape()) for k in f.keys()}
except Exception as e:  # noqa: BLE001
    out["draft_keys_err"] = repr(e)[:200]
try:
    src = inspect.getsource(mg.Gemma4TextModel.forward)
    out["textmodel_fwd_head"] = src[:200]
    i = src.find("shared_kv_states")
    out["textmodel_fwd_kv"] = src[max(0, i - 300): i + 900]
except Exception as e:  # noqa: BLE001
    out["fwd_err"] = repr(e)[:200]
print(json.dumps(out, indent=1))
