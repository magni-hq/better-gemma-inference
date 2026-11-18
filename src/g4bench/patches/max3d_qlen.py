"""Image patch ``max3d_qlen``: make vLLM v0.33.0's split-K ("3D") query-length limit an env switch.

Target: ``vllm/v1/attention/ops/triton_unified_attention.py`` (github.com/vllm-project/vllm tag v0.33.0, line 37):

    # Longest per-request query (e.g. 1 + num_speculative_tokens) run by split-K.
    MAX_3D_QUERY_LEN = 8

Why (D-079): with depth 8+ the verify q_len is 9+, so ``unified_attention`` (1070-1091) sends every layer to the 2D
kernel (``max_seqlen_q > MAX_3D_QUERY_LEN``), which has few CTAs at low concurrency: depth 8 cost ≈ 2.9 ms more per
step than depth 7 at 1K x 1 (D-078). The constant is a launch heuristic, not a kernel limit: 2D and 3D are the same
kernel with different grids and constexpr toggles (1112-1122), and the only hard constraint is split-K scratch rows,
which ``unified_attention`` checks itself (1089-1091: 3D -> 2D if scratch rows < query tokens). The backend
(backends/triton_attn.py 44, 175-180) imports the constant by name and sizes scratch with
``max_query_len_3d = min(query_len, MAX_3D_QUERY_LEN)``, so raising it here also sizes scratch for the longer
verify (and ``splitk_per_group``'s exact bound reads the same ``max_query_len_3d``).

What: ``MAX_3D_QUERY_LEN = int(os.environ.get("G4_MAX_3D_QLEN") or 8)``, read once at import. Unset: 8, upstream
behaviour byte-for-byte in effect. Same math either way (2D vs 3D only changes FP reduction order), so the class
of a config is unchanged. Pair with ``G4_PREFILL_ATTN_MIN_Q`` (prefill_attn_g4) >= the same value so verify rows
never reach the prefill kernel.
"""

from __future__ import annotations

NAME = "max3d_qlen"
MODULE = "vllm"
RELPATH = "v1/attention/ops/triton_unified_attention.py"  # relative to the vllm package directory
MARKER = "# g4bench:max3d_qlen"
ENV = "G4_MAX_3D_QLEN"

ANCHOR = "MAX_3D_QUERY_LEN = 8\n"
REPLACEMENT = (
    f"MAX_3D_QUERY_LEN = int(__import__(\"os\").environ.get(\"{ENV}\") or 8)  {MARKER}: env switch, unset = 8\n"
)


class PatchError(RuntimeError):
    pass


def patch_text(src: str) -> tuple[str, bool]:
    """Return (patched source, changed). Idempotent; raises PatchError unless the anchor occurs exactly once."""
    if MARKER in src:
        if src.count(REPLACEMENT) != 1:
            raise PatchError(f"{NAME}: file carries the marker but the patched line is missing or duplicated")
        return src, False
    n = src.count(ANCHOR)
    if n != 1:
        raise PatchError(f"{NAME}: anchor found {n} times (expected exactly 1): {ANCHOR!r}")
    return src.replace(ANCHOR, REPLACEMENT, 1), True
