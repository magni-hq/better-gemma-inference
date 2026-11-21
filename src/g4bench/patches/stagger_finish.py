"""Image patch ``stagger_finish``: closed-loop collision staggering in the vLLM scheduler (BENCHMARK-SPECIFIC, opt-in).

CLOSED-LOOP BENCHMARK EFFECT (D-101, D-122). InferenceX keeps c requests in flight and sends a replacement the moment
one finishes. With fixed 1024-token outputs requests finish in waves; when two finish in the same engine step their
replacements arrive together and the second waits a whole extra prefill (~0.55 s at 8K), which sets p90 TTFT at
c >= 4. If one of them instead finishes one step later (its last tokens come from the step that prefills the first
replacement), its replacement arrives after that prefill and pays no extra wait. Outputs are unchanged (only shorter
speculation for the held request), throughput is ~unchanged; the gain exists ONLY because arrivals follow
completions. With independent (open-loop) arrivals this just delays the held request's last token. Report any result
with it as benchmark-specific.

Target: ``vllm/v1/core/sched/scheduler.py`` of the pinned image (vLLM v0.33.0; github.com/vllm-project/vllm tag v0.33.0,
3783 lines, sha256 d76cc22257550972...). Like spec_stats this file is also the runtime: ``patch_text`` embeds its
absolute path (``/opt/g4patches/stagger_finish.py`` in the image) and the patched scheduler loads it by path, only when
``G4_STAGGER_FINISH=1``. Unset: the hook resolves to None on its first call and ``schedule()`` runs upstream code.

Edits (2 anchors, each exactly once in upstream):
  1. helper ``_g4_sf_hook(scheduler)`` inserted before ``class Scheduler(SchedulerInterface):`` (line 86).
  2. ``_g4_sf_hook(self)`` called in ``Scheduler.schedule`` right before ``# First, schedule the RUNNING requests.``
     (line 793), i.e. before any running request's ``num_new_tokens`` is computed.

Why that place (v0.33.0 line numbers): in the running loop ``num_new_tokens = request.num_tokens_with_spec +
num_output_placeholders - num_computed_tokens`` (836-840) and ``num_tokens_with_spec = len(all_token_ids) +
len(spec_token_ids)`` (request.py 299). The drafts actually verified are ``spec_token_ids[:num_scheduled_spec_tokens]``
(1010-1021) -> ``scheduled_spec_decode_tokens``. Shortening ``request.spec_token_ids`` BEFORE the loop therefore
shrinks both the scheduled query length and the draft list consistently (block allocation, token budget, the
runner's ``num_draft_tokens_np`` and ``qlen == drafts + 1``). The list is cleared after scheduling anyway (1025) and
refilled by ``update_draft_token_ids`` (2862) from the next propose, so the trim lives exactly one step. Rejection
rollback (2349-2364: ``num_computed_tokens -= num_draft - num_accepted``) uses ``len(scheduled_spec_decode_tokens)``,
so it stays exact with fewer drafts.

Per-request draft counts in one batch (v0.33.0 Model Runner V2): supported. The runner builds
``num_draft_tokens_np`` from ``len(scheduled_spec_decode_tokens[req])`` per request (model_runner.py 1345-1353),
``cu_num_logits`` from it (1427-1440), and ``combine_sampled_and_draft_tokens`` reads the first n drafts of each
request from the device-side ``req_states.draft_tokens`` (1510-1517), so a shorter list = a prefix of that request's
drafts. Cost: a step with a trimmed request is no longer a uniform decode batch (q_len != decode_query_len), so it
misses the FULL decode CUDA graph for that one step (piecewise / eager attention path instead). The dynamic-SD table
(``num_spec_tokens_to_schedule``, 1711-1715) is unaffected: it sets the NEXT propose's K from the batch size.

Trees (tree_spec, G4_TREE_BUDGETS): a tree request's drafts are N nodes in topological order (static templates and
dynamic trees alike, tree_spec ``step_rows`` / ``_inputs_dyn`` slice ``[:qlen]``; the same prefix rule tree_spec uses
for G4_TREE_MID_BUDGET). A prefix of k nodes has depth <= k, so k = remaining - 2 kept nodes still bound the accepted
path to remaining - 2 and the step's output to remaining - 1: the hold is guaranteed for trees too. A trimmed tree
request is a ragged row (qlen != 1 + N), handled like tree_spec's mixed/long-context steps (non-uniform -> no FULL
target graph for that step). A request trimmed to 0 drafts becomes a plain decode row after the tree requests
(``sort_batch_req_ids`` puts draft-less requests last); ``G4_STAGGER_FINISH_MIN_KEEP`` = 1 avoids that case if it
misbehaves (such requests are then treated as unstoppable).

Policy (each ``schedule()`` call, synchronous scheduling only; a request with output placeholders = async scheduling
is never touched):
  * a running request is a decode candidate iff it is not a prefill chunk and ``num_computed_tokens + 1 >=
    num_tokens``; its length-bounded remaining output r = min(max_tokens - num_output_tokens, max_model_len -
    num_tokens) (the two length stops of ``check_stop``, sched/utils.py 98-116). EOS / stop strings cannot be known in
    advance and are ignored: only length-bounded finishes are acted on (ignore_eos runs, like InferenceX, finish at
    exactly max_tokens; without ignore_eos an earlier EOS stop is untouched).
  * it CAN finish this step iff r <= min(d, depth cap) + 1 (d = len(spec_token_ids): every draft accepted plus the
    bonus token; depth cap = G4_STAGGER_FINISH_MAX_DEPTH, else G4_TREE_DEPTH (default 12) when G4_TREE_BUDGETS is set,
    since a tree of N nodes accepts at most its depth D; chains: no cap). Without the cap a 25-node tree would look
    finishable at r <= 26 and lose width for nothing.
  * if >= 2 requests can finish: keep the one with the smallest r (ties: first in ``self.running``) as-is; every other
    one with r - 2 >= MIN_KEEP gets ``spec_token_ids[:r - 2]`` (it can produce at most r - 1 tokens: cannot finish
    this step; next step its r is the smallest, so it is the one kept). Others (r too small to hold, e.g. r = 1 with
    no drafts) are counted as unavoidable collisions.
``G4_STAGGER_FINISH_RANKED=1`` (D-130): instead of holding every extra finisher one step (they can pile up again at
r = 1 and finish together, which then cannot be held), the k-th finisher by remaining length keeps r - k - 1 drafts so
the finishers leave one per step (as long as r >= k + 1). ``G4_STAGGER_FINISH_RANKED_MIN_PROMPT``: rank only finishers
with at least that many prompt tokens (D-130: at 1K several replacements share a prefill step, and ranking only delays).
Counters (host, cumulative): ``g4bench stagger_finish: {json}`` every G4_STAGGER_FINISH_LOG_EVERY (default 1000)
schedule calls, on the first call after a >= 2 s gap (so each benchmark point's tail is visible at the start of the
next) and at exit: steps, steps_multi (>= 2 possible finishers), trimmed (requests), drafts_cut (draft tokens removed),
unavoidable (extra finishers that could not be held), max_finishers.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import time

NAME = "stagger_finish"
MODULE = "vllm"
RELPATH = "v1/core/sched/scheduler.py"  # relative to the vllm package directory
MARKER = "# g4bench:stagger_finish"
ENV = "G4_STAGGER_FINISH"
ENV_LOG_EVERY = "G4_STAGGER_FINISH_LOG_EVERY"
ENV_MIN_KEEP = "G4_STAGGER_FINISH_MIN_KEEP"
ENV_MAX_DEPTH = "G4_STAGGER_FINISH_MAX_DEPTH"
ENV_RANKED = "G4_STAGGER_FINISH_RANKED"
ENV_RANKED_MIN_PROMPT = "G4_STAGGER_FINISH_RANKED_MIN_PROMPT"
ENVS = (ENV, ENV_LOG_EVERY, ENV_MIN_KEEP, ENV_MAX_DEPTH, ENV_RANKED, ENV_RANKED_MIN_PROMPT)
DEFAULT_LOG_EVERY = 1000
IDLE_FLUSH_S = 2.0
LOG_PREFIX = "g4bench stagger_finish: "
RUNTIME_PATH = str(pathlib.Path(__file__).resolve())

# --------------------------------------------------------------------------------------------------- text patch
HELPER_ANCHOR = """\
logger = init_logger(__name__)


class Scheduler(SchedulerInterface):
"""
HELPER_TEMPLATE = """\
logger = init_logger(__name__)


{marker} (g4inference-optimization-lab image patch): when {env}=1, of two or more
# requests that could reach max_tokens in the same step all but one get shorter speculation so they finish one step
# later (closed-loop benchmark effect, D-101). Unset: upstream.
_G4_SF_RUNTIME = {runtime!r}
_G4_SF = []


def _g4_sf_hook(scheduler):
    if not _G4_SF:
        import os

        mod = None
        if os.environ.get("{env}", "").strip().lower() in ("1", "true", "on", "yes"):
            import importlib.util
            import sys

            name = "g4patch_runtime_{name}"
            mod = sys.modules.get(name)
            if mod is None:
                spec = importlib.util.spec_from_file_location(name, _G4_SF_RUNTIME)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[name] = mod
                spec.loader.exec_module(mod)
        _G4_SF.append(mod)
    if _G4_SF[0] is not None:
        _G4_SF[0].hook(scheduler)


class Scheduler(SchedulerInterface):
"""

CALL_ANCHOR = """\
        # First, schedule the RUNNING requests.
        req_index = 0
"""
CALL_NEW = f"""\
        _g4_sf_hook(self)  {MARKER}
        # First, schedule the RUNNING requests.
        req_index = 0
"""


def edits(runtime_path: str = RUNTIME_PATH) -> tuple[tuple[str, str], ...]:
    """(anchor, replacement) pairs; anchors occur exactly once in the unpatched file."""
    helper = HELPER_TEMPLATE.format(marker=MARKER, env=ENV, runtime=runtime_path, name=NAME)
    return ((HELPER_ANCHOR, helper), (CALL_ANCHOR, CALL_NEW))


class PatchError(RuntimeError):
    pass


def patch_text(src: str, runtime_path: str = RUNTIME_PATH) -> tuple[str, bool]:
    """Return (patched source, changed). Idempotent; raises PatchError on any anchor mismatch."""
    eds = edits(runtime_path)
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


# ------------------------------------------------------------------------------------------------------ policy
# Pure Python on duck-typed vLLM Request objects (CPU-testable with fakes).
logger = logging.getLogger("vllm.g4patch." + NAME)


def _env_int(name: str, default: int, environ=None) -> int:
    raw = (os.environ if environ is None else environ).get(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def remaining(req, max_model_len: int) -> int | None:
    """Length-bounded output tokens left for a running decode request, or None if it is not a plain sync decode."""
    if getattr(req, "is_prefill_chunk", False) or getattr(req, "num_output_placeholders", 0):
        return None
    if req.num_computed_tokens + 1 < req.num_tokens:  # still prefilling (or resumed and catching up)
        return None
    max_tokens = getattr(req, "max_tokens", None)
    if max_tokens is None:
        return None
    return min(max_tokens - req.num_output_tokens, max_model_len - req.num_tokens)


def max_depth_from_env(environ=None) -> int:
    """Longest acceptable draft path per step: G4_STAGGER_FINISH_MAX_DEPTH, else tree_spec's G4_TREE_DEPTH (default
    12) when trees are on (G4_TREE_BUDGETS set: every tree mode cuts nodes at depth D), else 0 = no cap (chain)."""
    env = os.environ if environ is None else environ
    explicit = _env_int(ENV_MAX_DEPTH, 0, env)
    if explicit > 0:
        return explicit
    if env.get("G4_TREE_BUDGETS", "").strip():
        return max(_env_int("G4_TREE_DEPTH", 12, env), 1)
    return 0


def plan(running, max_model_len: int, min_keep: int = 0, max_depth: int = 0, ranked: bool = False,
         ranked_min_prompt: int = 0):
    """Decide this step's trims. Returns (trims [(request, keep_drafts)], n_finishers, n_unavoidable).

    A request can finish iff r <= min(len(spec_token_ids), max_depth or inf) + 1 (a tree of N nodes accepts at most
    its depth). Of >= 2 such requests the one with the smallest r (first
    in ``running`` on ties) is kept; each other one with r - 2 >= min_keep is trimmed to r - 2 drafts."""
    fin = []
    for i, req in enumerate(running):
        r = remaining(req, max_model_len)
        if r is None or r < 1:
            continue
        d = len(req.spec_token_ids)
        if max_depth > 0:
            d = min(d, max_depth)
        if r <= d + 1:
            fin.append((r, i, req, d))
    if len(fin) < 2:
        return [], len(fin), 0
    fin.sort(key=lambda t: (t[0], t[1]))
    trims, unavoidable = [], 0
    for rank, (r, _, req, d) in enumerate(fin[1:], start=1):
        # ranked (D-130): the k-th finisher keeps r - k - 1 drafts, so it cannot finish before k steps from now and the
        # finishers leave one per step; unranked: everyone but the first is held exactly one step (r - 2).
        rk = ranked and getattr(req, "num_prompt_tokens", 0) >= ranked_min_prompt
        keep = r - rank - 1 if rk else r - 2
        if keep >= min_keep and keep >= 0:
            trims.append((req, keep))
        else:
            unavoidable += 1
    return trims, len(fin), unavoidable


class Stagger:
    def __init__(self, environ=None, clock=time.monotonic):
        self.log_every = max(_env_int(ENV_LOG_EVERY, DEFAULT_LOG_EVERY, environ), 0)
        self.min_keep = max(_env_int(ENV_MIN_KEEP, 0, environ), 0)
        self.max_depth = max_depth_from_env(environ)
        self.ranked = (os.environ if environ is None else environ).get(ENV_RANKED, "").strip().lower() in ("1", "true", "on", "yes")
        self.ranked_min_prompt = max(_env_int(ENV_RANKED_MIN_PROMPT, 0, environ), 0)
        self.clock = clock
        self.last_t = None
        self.dirty = False
        self.c = dict(steps=0, steps_multi=0, trimmed=0, drafts_cut=0, unavoidable=0, max_finishers=0)

    def step(self, running, max_model_len: int) -> list:
        now = self.clock()
        if self.dirty and self.last_t is not None and now - self.last_t >= IDLE_FLUSH_S:
            self.log()
        self.last_t = now
        c = self.c
        c["steps"] += 1
        trims, n_fin, unavoidable = plan(running, max_model_len, self.min_keep, self.max_depth, self.ranked, self.ranked_min_prompt)
        if n_fin >= 2:
            c["steps_multi"] += 1
            c["unavoidable"] += unavoidable
            c["max_finishers"] = max(c["max_finishers"], n_fin)
            self.dirty = True
        for req, keep in trims:
            c["drafts_cut"] += len(req.spec_token_ids) - keep
            req.spec_token_ids = list(req.spec_token_ids[:keep])
            c["trimmed"] += 1
        if self.log_every and c["steps"] % self.log_every == 0:
            self.log()
        return trims

    def line(self) -> str:
        return LOG_PREFIX + json.dumps(self.c, sort_keys=True)

    def log(self) -> None:
        self.dirty = False
        logger.info("%s", self.line())


_STATE: list = []


def hook(scheduler) -> None:
    if not _STATE:
        st = Stagger()
        _STATE.append(st)
        import atexit

        atexit.register(st.log)
        logger.info("%s enabled (min_keep=%d, max_depth=%d, log_every=%d): closed-loop benchmark effect, D-101",
                    NAME, st.min_keep, st.max_depth, st.log_every)
    _STATE[0].step(scheduler.running, scheduler.max_model_len)
