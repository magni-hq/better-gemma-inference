"""Image patch ``tree_adapt``: pick the draft tree's node budget (and with it its depth) from recent acceptance.

Target: ``vllm/v1/core/sched/scheduler.py`` of the pinned image (vLLM v0.33.0, sha256 d76cc22257550972...).

Why (D-149): at 1K x 1 36 % of the tree steps accept all 12 drafted levels while 27 % accept at most 3, so one fixed
depth drafts too little in predictable text and too much elsewhere. The draft decode graphs are captured per node
budget and tree_spec can give a budget its own depth (``G4_TREE_DEPTHS``), so choosing the budget chooses the depth.
The choice uses host values the scheduler already has (accepted draft tokens per request): no GPU sync. Which drafts
are proposed changes, outputs do not.

What: ``update_from_output`` records each request's accepted count (exponential average, ``G4_TREE_ADAPT_ALPHA``,
default 1 = last step only); ``schedule`` maps the table's budget through ``G4_TREE_ADAPT``: comma list of
``base>alt@t`` (use ``alt`` when the mean over the scheduled requests is >= t) and ``base<alt@t`` (when <= t), first
match wins; ``@t:c`` limits a rule to steps whose longest request has at least c tokens (a longer context makes the
verify dearer and a draft pass relatively cheaper). A request without history counts as ``G4_TREE_ADAPT_INIT`` (default 6). ``G4_TREE_ADAPT_TAIL=n``: when no
scheduled request can need more than n tokens after this step (max_tokens left minus what the step is expected to
emit), the ``<`` budget is used whatever the acceptance: deeper drafts would be thrown away, and at a request's last
step they would sit on the GPU in front of the next prompt. ``G4_TREE_ADAPT_LOG=n`` logs the
accepted counts of single-request steps every n steps (measurement). Both unset: upstream behaviour.
"""

from __future__ import annotations

NAME = "tree_adapt"
MODULE = "vllm"
RELPATH = "v1/core/sched/scheduler.py"  # relative to the vllm package directory
MARKER = "# g4bench:tree_adapt"
ENV = "G4_TREE_ADAPT"

HELPER_ANCHOR = """\
class Scheduler(SchedulerInterface):
"""
HELPER = f'''\
{MARKER} (g4inference-optimization-lab image patch): draft budget from recent acceptance.
class _G4TreeAdapt:
    def __init__(self, environ=None):
        import os

        env = os.environ if environ is None else environ
        self.rules = []
        for part in env.get("{ENV}", "").replace(" ", "").split(","):
            if not part:
                continue
            op = ">" if ">" in part else "<"
            base, rest = part.split(op)
            alt, thr = rest.split("@")
            thr, _, ctx = thr.partition(":")
            self.rules.append((int(base), op, int(alt), float(thr), int(ctx or 0)))
        self.need_ctx = any(r[4] for r in self.rules)
        self.alpha = float(env.get("{ENV}_ALPHA", "").strip() or 1.0)
        self.tail = int(env.get("{ENV}_TAIL", "").strip() or 0)
        self.init = float(env.get("{ENV}_INIT", "").strip() or 6.0)
        self.log_every = int(env.get("{ENV}_LOG", "").strip() or 0)
        self.on = bool(self.rules or self.log_every)
        self.acc = {{}}
        self.seq = []
        self.picks = {{}}
        self.steps = 0

    def observe(self, req_id, num_draft, num_accepted, num_reqs):
        if not self.on:
            return
        prev = self.acc.get(req_id)
        if prev is None and len(self.acc) >= 4096:
            self.acc.clear()
        self.acc[req_id] = num_accepted if prev is None else prev + self.alpha * (num_accepted - prev)
        if self.log_every and num_reqs == 1:
            self.seq.append([num_draft, num_accepted])

    def pick(self, k, req_ids, requests=None):
        if not self.on or not req_ids:
            return k
        out = k
        if any(r[0] == k for r in self.rules):
            m = sum(self.acc.get(r, self.init) for r in req_ids) / len(req_ids)
            if self.tail and requests is not None:
                left = -1.0
                for r in req_ids:
                    q = requests[r]
                    left = max(left, q.max_tokens - q.num_output_tokens - 1 - self.acc.get(r, 0.0))
                if left <= self.tail:
                    m = float("-inf")
            longest = max(requests[r].num_tokens for r in req_ids) if self.need_ctx else 0
            for base, op, alt, thr, ctx in self.rules:
                if base == k and longest >= ctx and (m >= thr if op == ">" else m <= thr):
                    out = alt
                    break
            self.picks[out] = self.picks.get(out, 0) + 1
        self.steps += 1
        if self.log_every and self.steps % self.log_every == 0:
            logger.info("g4bench tree_adapt: picks %s seq %s", self.picks, str(self.seq).replace(" ", ""))
            self.seq = []
        return out


'''

OBSERVE_ANCHOR = """\
                num_accepted = max(len(generated_token_ids) - num_sampled, 0)
"""
OBSERVE_NEW = (
    OBSERVE_ANCHOR
    + f"""\
                _g4_ta = self.__dict__.get("_g4_ta")  {MARKER}
                if _g4_ta is not None:
                    _g4_ta.observe(
                        req_id,
                        num_draft_tokens,
                        num_accepted,
                        len(scheduler_output.num_scheduled_tokens),
                    )
"""
)

PICK_ANCHOR = """\
        scheduled_encoder_input_stats = None
"""
PICK_NEW = (
    f"""\
        _g4_ta = self.__dict__.get("_g4_ta")  {MARKER}
        if _g4_ta is None:
            _g4_ta = self._g4_ta = _G4TreeAdapt()
        num_spec_tokens_to_schedule = _g4_ta.pick(
            num_spec_tokens_to_schedule, list(num_scheduled_tokens), self.requests
        )

"""
    + PICK_ANCHOR
)

EDITS = ((HELPER_ANCHOR, HELPER + HELPER_ANCHOR), (OBSERVE_ANCHOR, OBSERVE_NEW), (PICK_ANCHOR, PICK_NEW))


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
