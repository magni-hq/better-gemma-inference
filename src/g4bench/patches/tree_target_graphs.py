"""Image patch ``tree_target_graphs``: FULL CUDA graphs for the chain fallback of tree speculation.

Target: ``vllm/v1/worker/gpu/cudagraph_utils.py`` (v0.33.0). With dynamic speculative decoding,
``CudaGraphManager._init_candidates`` (lines ~274-300) captures uniform-decode graphs only for ``1 + k`` with k in
the per-batch-size draft table. Tree configs replace the chain counts at small batch sizes with node budgets, but a
tree step that falls back to the D-deep chain (context gate ``G4_TREE_MAX_CTX``, ineligible request) tells the
scheduler D drafts, so the next verify is q_len D + 1 - with no captured graph it ran PIECEWISE (target) and the
draft prefill (the speculator's prefill graph manager uses the same code) ran without its FULL graph: at 8K x 4 the
fallback steps were ~13 % slower than the lead's chain steps. The helper adds D (``G4_TREE_DEPTH``, default 12) to
the capture set whenever ``G4_TREE_BUDGETS`` is set (``tree_draft_graphs`` does the same for the draft decode
graphs). Unset: the helper returns the table's counts, i.e. upstream behaviour.
"""

from __future__ import annotations

NAME = "tree_target_graphs"
MODULE = "vllm"
RELPATH = "v1/worker/gpu/cudagraph_utils.py"
MARKER = "# g4bench:tree_target_graphs"

HELPER_ANCHOR = """\
class AttentionState(NamedTuple):
"""
HELPER = f"""\
{MARKER} (g4inference-optimization-lab image patch): decode graph counts.
def _g4_tree_capture_ks(ks) -> set:
    import os

    ks = set(ks)
    raw = os.environ.get("G4_TREE_BUDGETS", "").strip()
    if raw:
        ks.add(int(os.environ.get("G4_TREE_DEPTH", "").strip() or 12))
        if os.environ.get("G4_TREE_ADAPT", "").strip():  # budgets only tree_adapt picks are not in the table
            ks |= {{int(x) for x in raw.split(",") if x.strip()}}
    return ks


"""

KS_ANCHOR = """\
                    for num_spec in dense_schedule[1:]
"""
KS_NEW = f"""\
                    for num_spec in _g4_tree_capture_ks(dense_schedule[1:])  {MARKER}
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
