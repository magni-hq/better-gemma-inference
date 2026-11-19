"""Image patch ``tree_draft``: the draft's first row after a tree verify (runtime: ``tree_spec``).

Target: ``vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py`` (v0.33.0) AFTER
``mtp_draft_prefill_last`` (two anchors are its inserted guard lines). With ``G4_TREE_BUDGETS`` unset every added
branch is a cached ``None`` check and the speculator behaves exactly as before.

After a tree verify the accepted path is p_0..p_a; vLLM's ``prepare_prefill_inputs`` puts the bonus token at row
q0 + a (``query_len - num_rejected - 1``), but the hidden state that must seed the draft is the accepted leaf's,
row q0 + p_a, at position ctx + a. Edit 1 (after ``prepare_prefill_inputs``) moves ``last_token_indices``, the bonus
input id and the position there (``tree_spec.TreeRuntime.fix_prefill``); edits 2-3 make ``mtp_draft_prefill_last``'s
1-row draft prefill (gather of rows ``last_token_indices``, seq_len = ctx + a + 1 over the compacted KV) run for such
steps even when the verify batch was a FULL-graph decode batch (the full-batch draft prefill would attend over the
uncompacted tree slots by index).
"""

from __future__ import annotations

import importlib.util
import pathlib

_HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("g4patch_tree_spec", _HERE / "tree_spec.py")
TS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TS)

NAME = "tree_draft"
MODULE = "vllm"
RELPATH = "v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py"
MARKER = "# g4bench:tree_draft"
RUNTIME_PATH = str(_HERE / "tree_spec.py")

LOGGER_ANCHOR = """\
logger = init_logger(__name__)
"""
HELPER_TEMPLATE = """\

{marker} (g4inference-optimization-lab image patch): tree speculation draft row when
# {env} is set (runtime: {runtime}). Unset: upstream.
{loader}

def _g4_tree_last_row():
    rt = _g4_tree_rt()
    return rt is not None and rt.prefill_last_row()
"""

FIX_ANCHOR = """\
        if self.pcp_manager is not None:
            self.pcp_manager.prepare_draft_prefill(
"""
FIX_ADD = f"""\
        if _g4_tree_rt() is not None:  {MARKER}
            _g4_tree_rt().hook("fix_prefill", self, input_batch, num_reqs)
"""

GUARD_FULL_ANCHOR = """\
            and prefill_batch_desc.cg_mode != CUDAGraphMode.FULL
"""
GUARD_FULL_NEW = f"""\
            and (  {MARKER}
                prefill_batch_desc.cg_mode != CUDAGraphMode.FULL or _g4_tree_last_row()
            )
"""
GUARD_QLEN_ANCHOR = """\
            and int(max_query_len) > self.num_speculative_steps + 1
"""
GUARD_QLEN_NEW = f"""\
            and (  {MARKER}
                int(max_query_len) > self.num_speculative_steps + 1 or _g4_tree_last_row()
            )
"""


def edits(runtime_path: str = RUNTIME_PATH) -> tuple[tuple[str, str], ...]:
    helper = HELPER_TEMPLATE.format(marker=MARKER, env=TS.ENV, runtime=runtime_path, loader=TS.loader(runtime_path))
    return ((LOGGER_ANCHOR, LOGGER_ANCHOR + helper), (FIX_ANCHOR, FIX_ADD + FIX_ANCHOR),
            (GUARD_FULL_ANCHOR, GUARD_FULL_NEW), (GUARD_QLEN_ANCHOR, GUARD_QLEN_NEW))


def patch_text(src: str, runtime_path: str = RUNTIME_PATH) -> tuple[str, bool]:
    return TS.apply_edits(NAME, MARKER, src, edits(runtime_path))
