"""Image patch ``split_prefill``: a newly admitted prompt runs in a step of its own instead of joining a decode step.

Target: ``vllm/v1/core/sched/scheduler.py`` of the pinned image (vLLM v0.33.0, sha256 d76cc22257550972...).

Why (D-147): vLLM mixes a waiting prompt into the running requests' decode step, so its first token waits for their
verify rows too (D-146: mixed 1K steps 71-76 ms). With the prompt alone in the step it gets its token earlier, and the
running requests resume right after with the drafts they already hold (drafts and tree state live in the request slots,
the draft model shares the target's KV). Depends only on the queue, not on how requests arrive. Outputs unchanged.

What: ``G4_SPLIT_PREFILL`` = largest running + waiting load at which to split (unset / 0: upstream). When something waits
and some running request decodes, the RUNNING loop skips decoding requests for this step; never two split steps in a row,
so decodes cannot starve and a step in which nothing could be admitted is followed by a normal one. The number of draft
tokens of a split step is looked up for all running requests (they verify together next), not for the prompt alone.
"""

from __future__ import annotations

NAME = "split_prefill"
MODULE = "vllm"
RELPATH = "v1/core/sched/scheduler.py"  # relative to the vllm package directory
MARKER = "# g4bench:split_prefill"
ENV = "G4_SPLIT_PREFILL"

START_ANCHOR = """\
        # First, schedule the RUNNING requests.
        req_index = 0
"""
START_NEW = f"""\
        _g4_sp_load = self.__dict__.get("_g4_sp_load")  {MARKER}
        if _g4_sp_load is None:
            _g4_sp_load = self._g4_sp_load = int(
                __import__("os").environ.get("{ENV}") or 0
            )
            self._g4_sp_last = False
        _g4_split = bool(
            _g4_sp_load
            and not self._g4_sp_last
            and self.waiting
            and self._pause_state == PauseState.UNPAUSED
            and len(self.running) < self.max_num_active_reqs
            and len(self.running) + len(self.waiting) <= _g4_sp_load
            and any(not r.is_prefill_chunk for r in self.running)
        )
        self._g4_sp_last = _g4_split

        # First, schedule the RUNNING requests.
        req_index = 0
"""

SKIP_ANCHOR = """\
            request = self.running[req_index]
            if input_budget <= draft_slots:
                break
"""
SKIP_NEW = """\
            request = self.running[req_index]
            if _g4_split and not request.is_prefill_chunk:
                req_index += 1
                continue
            if input_budget <= draft_slots:
                break
"""

K_ANCHOR = """\
            num_spec_tokens_to_schedule = self.dynamic_sd_lookup[
                len(num_scheduled_tokens)
            ]
"""
K_NEW = """\
            num_spec_tokens_to_schedule = self.dynamic_sd_lookup[
                len(self.running) if _g4_split else len(num_scheduled_tokens)
            ]
"""

EDITS = ((START_ANCHOR, START_NEW), (SKIP_ANCHOR, SKIP_NEW), (K_ANCHOR, K_NEW))


class PatchError(RuntimeError):
    pass


def patch_text(src: str) -> tuple[str, bool]:
    """Return (patched source, changed). Idempotent; raises PatchError unless each anchor occurs exactly once."""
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
