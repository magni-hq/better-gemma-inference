"""Image patch ``last_layer_tail_arm``: model_runner.py half of ``last_layer_tail`` (arms it before each forward)."""

from __future__ import annotations

NAME = "last_layer_tail_arm"
MODULE = "vllm"
RELPATH = "v1/worker/gpu/model_runner.py"
MARKER = "# g4bench:last_layer_tail_arm"
ANCHOR = """\
        # Run model.
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
"""
NEW = f"""\
        import sys as _g4_sys  {MARKER}

        _g4_llt = _g4_sys.modules.get("g4patch_runtime_last_layer_tail")
        if _g4_llt is not None:
            _g4_llt.arm(self, batch_desc, input_batch, dummy_run)

""" + ANCHOR


class PatchError(RuntimeError):
    pass


def patch_text(src: str) -> tuple[str, bool]:
    """Return (patched source, changed). Idempotent; raises PatchError unless the anchor occurs exactly once."""
    if MARKER in src:
        if src.count(NEW) != 1:
            raise PatchError(f"{NAME}: file carries the marker but the patched block is missing or duplicated")
        return src, False
    n = src.count(ANCHOR)
    if n != 1:
        raise PatchError(f"{NAME}: anchor found {n} times (expected exactly 1):\n{ANCHOR}")
    return src.replace(ANCHOR, NEW, 1), True
