"""Image patch ``prefill_cap``: cap the number of waiting requests admitted per scheduler step (env switch).

Target: ``vllm/v1/core/sched/scheduler.py`` of the pinned image (vLLM v0.33.0, github.com/vllm-project/vllm tag v0.33.0,
3783 lines, sha256 d76cc22257550972...), the WAITING loop of ``Scheduler.schedule`` (1049-1075).

Why (D-128): when many prompts arrive at once (the first burst of a closed-loop benchmark, or a traffic spike) vLLM
packs as many as fit the token budget into one step, so all of them get their first token only when the whole
multi-prompt prefill ends (1K x 16: 9 prompts per 576 ms step, the rest at 967 ms). Admitting at most N new requests
per step gives the first ones their token after one short prefill and lowers mean TTFT for the same total prefill
work (shortest-first order inside the burst), at a small cost in prefill GEMM efficiency (M ~ 1K instead of ~9K).
With one 8K prompt per step already, long prompts are unaffected. Outputs unchanged (scheduling order only).

What: one edit in the WAITING loop, right after the ``max_num_active_reqs`` check: read ``G4_PREFILL_CAP`` once per
scheduler instance (cached as ``self._g4_pc``) and ``break`` once ``len(scheduled_new_reqs) +
len(scheduled_resumed_reqs)`` reaches it. ``G4_PREFILL_CAP_MAX_LOAD`` (0 = always): apply the cap only while running + waiting
requests <= that load (D-128: at 1K x 64 a one-at-a-time 64-prompt burst and queued steady arrivals cost p90; at
c <= 16 the cap helps). Unset / 0: upstream behaviour. Single anchor, independent of
stagger_finish's (either order applies).
"""

from __future__ import annotations

NAME = "prefill_cap"
MODULE = "vllm"
RELPATH = "v1/core/sched/scheduler.py"  # relative to the vllm package directory
MARKER = "# g4bench:prefill_cap"
ENV = "G4_PREFILL_CAP"
ENV_MAX_LOAD = "G4_PREFILL_CAP_MAX_LOAD"

LOOP_ANCHOR = """\
                num_running = len(self.running) + self.num_waiting_for_streaming_input
                if num_running >= self.max_num_active_reqs:
                    break
"""
LOOP_NEW = f"""\
                num_running = len(self.running) + self.num_waiting_for_streaming_input
                if num_running >= self.max_num_active_reqs:
                    break
                _g4_pc = self.__dict__.get("_g4_pc")  {MARKER}
                if _g4_pc is None:
                    _g4_env = __import__("os").environ
                    _g4_pc = self._g4_pc = (
                        int(_g4_env.get("{ENV}") or 0), int(_g4_env.get("{ENV_MAX_LOAD}") or 0)
                    )
                if (
                    _g4_pc[0]
                    and (not _g4_pc[1] or len(self.running) + len(self.waiting) <= _g4_pc[1])
                    and len(scheduled_new_reqs) + len(scheduled_resumed_reqs) >= _g4_pc[0]
                ):
                    break
"""


def edits() -> tuple[tuple[str, str], ...]:
    return ((LOOP_ANCHOR, LOOP_NEW),)


class PatchError(RuntimeError):
    pass


def patch_text(src: str) -> tuple[str, bool]:
    """Return (patched source, changed). Idempotent; raises PatchError unless each anchor occurs exactly once."""
    eds = edits()
    if MARKER in src:
        for _, new in eds:
            if src.count(new) != 1:
                raise PatchError(f"{NAME}: file carries the marker but a patched block is missing or duplicated")
        return src, False
    out = src
    for anchor, new in eds:
        n = out.count(anchor)
        if n != 1:
            raise PatchError(f"{NAME}: anchor found {n} times (expected exactly 1):\n{anchor}")
        out = out.replace(anchor, new, 1)
    return out, True
