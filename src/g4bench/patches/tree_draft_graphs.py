"""Image patch ``tree_draft_graphs``: draft decode CUDA graphs for tree steps (stdlib-only helper, no runtime).

Target: ``vllm/v1/worker/gpu/spec_decode/target_dependent_ar/cudagraph_utils.py`` (v0.33.0, 117 lines).
With dynamic speculative decoding the draft's fused decode loop is captured once per draft count of the schedule
(``capture``, line 72). A tree step's scheduled count is a node budget N (e.g. 48) but it runs D draft passes
(G4_TREE_DEPTH, 12), so the capture set maps every tree budget to D (and drops the N-pass loops, which tree steps
never run). Side-chain (``G4_TREE_SIDE`` > 0) and dynamic (``G4_TREE_DYN``) modes keep the budgets: those graphs
run their multi-row loops. D itself is always captured: a context-gated / ineligible tree step drafts the D-chain.
``G4_TREE_BUDGETS`` unset: the helper returns ``set(dense_schedule)``, i.e. upstream behaviour.
"""

from __future__ import annotations

NAME = "tree_draft_graphs"
MODULE = "vllm"
RELPATH = "v1/worker/gpu/spec_decode/target_dependent_ar/cudagraph_utils.py"
MARKER = "# g4bench:tree_draft_graphs"

HELPER_ANCHOR = """\
@dataclass(frozen=True)
class SpeculatorBatchDescriptor(BatchExecutionDescriptor):
"""
HELPER = f"""\
{MARKER} (g4inference-optimization-lab image patch): draft counts to capture.
def _g4_tree_draft_ks(dense_schedule) -> set:
    import os

    ks = set(dense_schedule)
    raw = os.environ.get("G4_TREE_BUDGETS", "").strip()
    if not raw:
        return ks
    depth = int(os.environ.get("G4_TREE_DEPTH", "").strip() or 12)
    dyn = os.environ.get("G4_TREE_DYN", "").strip().lower() in ("1", "true", "on", "yes")
    if dyn or int(os.environ.get("G4_TREE_SIDE", "").strip() or 0) > 0:
        # side chains / dynamic tree: the budget itself selects their decode graphs; D for the chain fallback;
        # budgets only tree_adapt picks are not in the table
        if os.environ.get("G4_TREE_ADAPT", "").strip():
            ks |= {{int(x) for x in raw.split(",") if x.strip()}}
        return ks | {{depth}}
    budgets = {{int(x) for x in raw.split(",") if x.strip()}}
    return (ks - budgets) | {{depth}}  # leaf trees and the chain fallback both run D passes


"""

KS_ANCHOR = """\
                    for k in sorted(set(dense_schedule) - {0, 1}, reverse=True)
"""
KS_NEW = f"""\
                    for k in sorted(  {MARKER}
                        _g4_tree_draft_ks(dense_schedule) - {{0, 1}}, reverse=True
                    )
"""

EDITS = ((HELPER_ANCHOR, HELPER + HELPER_ANCHOR), (KS_ANCHOR, KS_NEW))


class PatchError(RuntimeError):
    pass


def patch_text(src: str) -> tuple[str, bool]:
    """Return (patched source, changed). Idempotent; raises PatchError on any anchor mismatch."""
    if MARKER in src:
        for _, new in EDITS:
            if src.count(new) != 1:
                raise PatchError(f"{NAME}: file carries the marker but a patched block is missing or duplicated")
        return src, False
    out = src
    for anchor, new in EDITS:
        n = out.count(anchor)
        if n != 1:
            raise PatchError(f"{NAME}: anchor found {n} times (expected exactly 1):\n{anchor}")
        out = out.replace(anchor, new, 1)
    return out, True
