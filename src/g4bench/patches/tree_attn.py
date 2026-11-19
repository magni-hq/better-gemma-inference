"""Image patch ``tree_attn``: tree-mask verify attention for tree speculative decoding (runtime: ``tree_spec``).

Target: ``vllm/v1/attention/backends/triton_attn.py`` (v0.33.0) AFTER ``splitk_per_group`` and ``prefill_attn_g4``
(two anchors are prefill_attn_g4's inserted text, so the image must apply it first; the tree config uses both).
With ``G4_TREE_BUDGETS`` unset ``_g4_tree_rt()`` is None and ``forward`` runs exactly as before.

``TritonAttentionImpl.forward`` asks the runtime for a plan (target layers of tree-routed steps only; the draft's
KV-shared Q-only layers never): a pure tree batch (every request is a tree request: all FULL-graph decode batches)
runs ``tree_verify_attention`` and returns, skipping vLLM's kernel; a mixed batch (tree requests + a prefill chunk,
eager/PIECEWISE only) lets prefill_attn_g4 / unified_attention compute the whole batch first and then overwrites the
tree requests' rows with the tree kernel, at both return points.
"""

from __future__ import annotations

import importlib.util
import pathlib

_HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("g4patch_tree_spec", _HERE / "tree_spec.py")
TS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TS)

NAME = "tree_attn"
MODULE = "vllm"
RELPATH = "v1/attention/backends/triton_attn.py"
MARKER = "# g4bench:tree_attn"
RUNTIME_PATH = str(_HERE / "tree_spec.py")

LOGGER_ANCHOR = """\
logger = init_logger(__name__)
"""
HELPER_TEMPLATE = """\

{marker} (g4inference-optimization-lab image patch): tree verify attention when
# {env} is set (runtime: {runtime}). Unset: upstream.
{loader}"""

PRE_ANCHOR = """\
        if attn_metadata.g4_pfa is not None:  # g4bench:prefill_attn_g4
"""
PRE_ADD = f"""\
        g4_tree = None  {MARKER}
        if _g4_tree_rt() is not None:
            g4_tree = _g4_tree_rt().attn_plan(self, layer, attn_metadata)
            if g4_tree is not None and g4_tree.pure:
                _g4_tree_rt().attn_run(
                    g4_tree, self, query, key_cache, value_cache, output, attn_metadata
                )
                return output
"""

PFA_RETURN_ANCHOR = """\
                if g4_rest.num_reqs == 0:
                    return output
"""
PFA_RETURN_NEW = f"""\
                if g4_rest.num_reqs == 0:
                    if g4_tree is not None:  {MARKER}
                        _g4_tree_rt().attn_run(
                            g4_tree, self, query, key_cache, value_cache, output, attn_metadata
                        )
                    return output
"""

END_ANCHOR = """\
                layer, "mm_prefix_clamp_sliding_window", False
            ),
        )

        return output
"""
END_NEW = f"""\
                layer, "mm_prefix_clamp_sliding_window", False
            ),
        )

        if g4_tree is not None:  {MARKER}
            _g4_tree_rt().attn_run(
                g4_tree, self, query, key_cache, value_cache, output, attn_metadata
            )
        return output
"""


def edits(runtime_path: str = RUNTIME_PATH) -> tuple[tuple[str, str], ...]:
    helper = HELPER_TEMPLATE.format(marker=MARKER, env=TS.ENV, runtime=runtime_path, loader=TS.loader(runtime_path))
    return ((LOGGER_ANCHOR, LOGGER_ANCHOR + helper), (PRE_ANCHOR, PRE_ADD + PRE_ANCHOR),
            (PFA_RETURN_ANCHOR, PFA_RETURN_NEW), (END_ANCHOR, END_NEW))


def patch_text(src: str, runtime_path: str = RUNTIME_PATH) -> tuple[str, bool]:
    return TS.apply_edits(NAME, MARKER, src, edits(runtime_path))
