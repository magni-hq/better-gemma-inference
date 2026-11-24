"""Image patch ``route_first``: try the generation routes first when the API server matches a request.

FastAPI tries every registered route in order until one matches; with ``G4_ROUTE_FIRST=1`` POST /v1/completions and
/v1/chat/completions are moved to the front (order otherwise unchanged). Unset: upstream.

Target: ``vllm/entrypoints/launchers/app.py``, build_app.
"""

from __future__ import annotations

NAME = "route_first"
MODULE = "vllm"
RELPATH = "entrypoints/launchers/app.py"  # relative to the vllm package directory
MARKER = "# g4bench:route_first"
ENV = "G4_ROUTE_FIRST"

ANCHOR = """\
    app = sagemaker_standards_bootstrap(app)
    return app
"""
NEW = f"""\
    app = sagemaker_standards_bootstrap(app)
    import os as _g4_os  {MARKER} (unset {ENV}: upstream)

    if _g4_os.environ.get("{ENV}", "").strip() == "1":
        _g4_first = ("/v1/completions", "/v1/chat/completions")
        app.router.routes.sort(key=lambda r: getattr(r, "path", None) not in _g4_first)
    return app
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
