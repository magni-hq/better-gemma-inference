"""Image patch ``output_spin``: spin instead of sleeping while a step's sampled tokens are copied to the host.

vLLM v0.33.0 waits for the copy on a blocking (sleeping) CUDA event; the wake-up is added to every token. With
``G4_OUTPUT_SPIN=1`` the event is a spinning one: the engine-core thread polls for the end of the copy without the GIL
(one CPU core). Outputs are unchanged. Unset: upstream.

Target: ``vllm/v1/worker/gpu/async_utils.py``, AsyncOutput.__init__ (the pooling twin is left alone).
"""

from __future__ import annotations

NAME = "output_spin"
MODULE = "vllm"
RELPATH = "v1/worker/gpu/async_utils.py"  # relative to the vllm package directory
MARKER = "# g4bench:output_spin"
ENV = "G4_OUTPUT_SPIN"

ANCHOR = """\
        self.copy_event = torch.cuda.Event(blocking=True)
        self._has_fault: torch.Tensor | None = None
"""
NEW = f"""\
        import os as _g4_os  {MARKER} (unset {ENV}: upstream)

        _g4_spin = _g4_os.environ.get("{ENV}", "").strip() == "1"
        self.copy_event = torch.cuda.Event(blocking=not _g4_spin)
        self._has_fault: torch.Tensor | None = None
"""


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
