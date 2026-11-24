"""Image patch ``spec_stats``: speculative-decoding acceptance statistics from real serving (measurement only).

Target: ``vllm/v1/worker/gpu/model_runner.py`` of the pinned image (vLLM v0.33.0; github.com/vllm-project/vllm tag
v0.33.0, 2519 lines, sha256 9145e2601f9e93db...977550121). Like mtp_draft_head_q this file is also the runtime:
``patch_text`` embeds its absolute path (``/opt/g4patches/spec_stats.py`` in the image) and the patched runner loads
it with ``importlib`` by path, only when ``G4_SPEC_STATS`` is set.

Purpose: decide whether tree speculation pays. Per engine step and per request it records the accepted length, the
depth of the first rejection, the target's token there (the correction token the rejection sampler emits) and where
that token ranks among the draft's top 8 candidates at that depth (exact BF16 rescored logits from the
mtp_draft_head_q runtime), plus the draft's rank-1 softmax probability (over its 32 rescored logits) at every
drafted depth. Cumulative counts are logged as one INFO line ``g4bench spec_stats: {json}`` every
``G4_SPEC_STATS_EVERY`` (default 200) drafted steps, after 2 s without a step (so each benchmark point's tail is
flushed while the server idles), and at shutdown/exit. ``g4bench.spec_stats_report`` parses them from server.log.

Where the data lives (vLLM v0.33.0 Model Runner V2, greedy chain speculation, Gemma4Speculator =
TargetDependentARSpeculator):
  * Draft tokens: ``propose`` returns ``draft_tokens[:num_reqs]`` [num_reqs, num_spec] in batch-row order (draft
    step j writes column j: tdar/speculator.py 476 for j = 0, ``_update_draft_inputs_kernel`` 912-918 for j >= 1,
    with ``current_draft_step`` = j on the device: reset to 0 by ``_prepare_prefill_inputs_kernel``, ``fill_(step)``
    at 528/623). ``sample_tokens`` scatters them to request slots: ``req_states.draft_tokens[idx_mapping] =
    draft_tokens`` (model_runner.py 2326). The next step verifies exactly those tokens.
  * Verdict: ``sample`` (model_runner.py 2200-2202) returns the rejection sampler's ``sampled_token_ids``
    [num_reqs, num_spec + 1], ``num_sampled`` (accepted + 1 for a drafted request; 0 for a non-final prefill chunk)
    and ``num_rejected`` (= num_logits - num_sampled = num_drafts - accepted; input_batch.py 517-542). So per row:
    accepted a = num_sampled - 1, drafts n = a + num_rejected, first rejection at depth a iff a < n, and
    ``sampled[i, a]`` is the target's token at that depth (``post_update`` takes ``sampled[i, num_sampled - 1]`` as
    the last token, input_batch.py 599-603).
  * Draft candidates: mtp_draft_head_q's ``DraftHeadQ.enable_stats`` makes every draft-head call write its top 8
    to [batch row, depth] buffers (inside the draft CUDA graphs; depth read from ``current_draft_step``). After
    ``propose`` this runtime copies rows [0, num_reqs) to [slot, depth] buffers (``slot_ids[idx_mapping] = ...``,
    eager, same indexing as upstream's draft_tokens scatter). At the next verify they are read for slot, depth a.

Edits (all calls go through one module-level ``_g4_ss_hook(event, *args)``; env unset -> it only checks a cached
None and returns, so the runner behaves exactly as upstream):
  1. module level, before ``class GPUModelRunner``: the hook (lazy env check + load of this file).
  2. ``load_model`` (line 418), right after ``self.speculator.load_model(self.model)``: ``"bind"``. Before CUDA-graph
     capture (``capture_model`` runs later), so the draft head's stats buffers and step pointer are captured.
  3. ``sample_tokens`` (line 2202), right after ``self.sample(...)``: ``"verify"``. Before ``propose`` overwrites
     ``req_states.draft_tokens``. Gathers per row (ns, nr, sampled[a], draft_tokens[slot, a], slot_ids[slot, a, :8],
     slot_p1[slot, :]) on the GPU (~8 small torch ops) and starts ONE non_blocking D2H copy pair into pinned
     buffers plus an event; the host counters are updated from those buffers at the next step (the event is long
     complete by then, so no stall in the step loop).
  4. ``sample_tokens`` (line 2326), after the draft_tokens scatter: ``"proposed"`` (row -> slot copy).
  5. ``shutdown`` (line 2406), first statement: ``"shutdown"`` (final flush + log). An ``atexit`` hook is the
     fallback when the engine process exits without calling it.
``G4_SPEC_STATS_TRACE=1`` additionally logs the raw per-step rows (``g4bench spec_trace: <base64 of zlib>``, one line
per TRACE_STEPS verified steps; format: ``TraceWriter`` / ``read_trace``) for the offline adaptive-verification study
(kernels/adaptive_sim.py): slot, num_sampled, num_rejected and the rank-1 probability of every draft depth.
Any exception inside the runtime is logged once and disables the statistics; it never fails a step.

Overhead (estimates, not measured): per draft call one extra Triton launch (M programs, re-gathers the 32 BF16 head
rows = 64 KiB per row; ~3-6 us at M <= 32), i.e. ~40-70 us per 12-deep step; per verify ~8 torch launches + 2
small async copies (~40-80 us host, overlapped). At c=1 (~10-20 ms per step) <= 1 %; it is a measurement config.
Without mtp_draft_head_q active (``G4_DRAFT_HEAD_Q`` unset) only the acceptance histograms are recorded.

Unverified (CPU-only authoring): GPU execution inside vLLM; the counter math and the draft-head ranking are tested on
CPU (torch reference path).
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import pathlib
import threading
import time

NAME = "spec_stats"
MODULE = "vllm"
RELPATH = "v1/worker/gpu/model_runner.py"  # relative to the vllm package directory
MARKER = "# g4bench:spec_stats"
ENV = "G4_SPEC_STATS"
ENV_EVERY = "G4_SPEC_STATS_EVERY"
ENV_TRACE = "G4_SPEC_STATS_TRACE"
DEFAULT_EVERY = 200
TOPN = 8
IDLE_FLUSH_S = 2.0
LOG_PREFIX = "g4bench spec_stats: "
TRACE_PREFIX = "g4bench spec_trace: "
TRACE_STEPS = 32
RANK_BUCKETS = ("1", "2", "3-4", "5-8", ">8")
P1_BINS = 10
RUNTIME_PATH = str(pathlib.Path(__file__).resolve())

# --------------------------------------------------------------------------------------------------- text patch
HELPER_ANCHOR = """\


class GPUModelRunner(LoRAModelRunnerMixin):
"""
HELPER_TEMPLATE = """\


{marker} (g4inference-optimization-lab image patch): when {env}=1, per-step
# speculative acceptance statistics are logged ("g4bench spec_stats: {{json}}"). Unset: upstream.
_G4_SS_RUNTIME = {runtime!r}
_G4_SS = []


def _g4_ss_hook(event, *args):
    if not _G4_SS:
        import os

        mod = None
        if os.environ.get("{env}", "").strip().lower() in ("1", "true", "on", "yes"):
            import importlib.util
            import sys

            name = "g4patch_runtime_{name}"
            mod = sys.modules.get(name)
            if mod is None:
                spec = importlib.util.spec_from_file_location(name, _G4_SS_RUNTIME)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[name] = mod
                spec.loader.exec_module(mod)
        _G4_SS.append(mod)
    if _G4_SS[0] is not None:
        _G4_SS[0].hook(event, *args)
"""

BIND_ANCHOR = """\
                    self.speculator.load_model(self.model)
                    eplb_models_added = self.eplb.maybe_register_speculator(
"""
BIND_NEW = f"""\
                    self.speculator.load_model(self.model)
                    _g4_ss_hook("bind", self)  {MARKER}
                    eplb_models_added = self.eplb.maybe_register_speculator(
"""

VERIFY_ANCHOR = """\
        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states, input_batch, grammar_output
        )
"""
VERIFY_NEW = f"""\
        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states, input_batch, grammar_output
        )
        _g4_ss_hook("verify", self, input_batch, sampler_output, num_sampled, num_rejected)  {MARKER}
"""

PROPOSED_ANCHOR = """\
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
"""
PROPOSED_NEW = f"""\
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
            _g4_ss_hook("proposed", self, input_batch)  {MARKER}
"""

SHUTDOWN_ANCHOR = '''\
        memory is reclaimable when running in the same process."""
        torch.accelerator.synchronize()
'''
SHUTDOWN_NEW = f'''\
        memory is reclaimable when running in the same process."""
        _g4_ss_hook("shutdown", self)  {MARKER}
        torch.accelerator.synchronize()
'''


def edits(runtime_path: str = RUNTIME_PATH) -> tuple[tuple[str, str], ...]:
    """(anchor, replacement) pairs; anchors occur exactly once in the unpatched file and replacements keep them."""
    helper = HELPER_TEMPLATE.format(marker=MARKER, env=ENV, runtime=runtime_path, name=NAME)
    return ((HELPER_ANCHOR, helper + HELPER_ANCHOR), (BIND_ANCHOR, BIND_NEW), (VERIFY_ANCHOR, VERIFY_NEW),
            (PROPOSED_ANCHOR, PROPOSED_NEW), (SHUTDOWN_ANCHOR, SHUTDOWN_NEW))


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


# ------------------------------------------------------------------------------------------------ counter math
# Pure numpy (no torch): the host side of the statistics and what the CPU tests exercise.
logger = logging.getLogger("vllm.g4patch." + NAME)


def requested(environ=None) -> bool:
    return (os.environ if environ is None else environ).get(ENV, "").strip().lower() in ("1", "true", "on", "yes")


def requested_every(environ=None) -> int:
    raw = (os.environ if environ is None else environ).get(ENV_EVERY, "").strip()
    if not raw:
        return DEFAULT_EVERY
    try:
        return max(1, int(raw))
    except ValueError:
        raise ValueError(f"{ENV_EVERY}={raw!r} is not an integer") from None


def trace_requested(environ=None) -> bool:
    return (os.environ if environ is None else environ).get(ENV_TRACE, "").strip().lower() in ("1", "true", "on", "yes")


class TraceWriter:
    """Raw per-step rows. One log line = base64(zlib(JSON header + uint16 rows)): header ``{"depth": D, "rows": [n of
    each step]}``, row = slot, num_sampled, num_rejected, D x rank-1 probability (65535 = 1.0; 0 also = unknown)."""

    def __init__(self, depth: int, steps: int = TRACE_STEPS):
        self.depth, self.every = int(depth), int(steps)
        self.rows: list[int] = []
        self.parts: list[bytes] = []

    def add(self, slot, ns, nr, p1) -> str | None:
        import numpy as np

        ns, nr = np.asarray(ns, np.int64), np.asarray(nr, np.int64)
        keep = (ns > 0) & (ns - 1 + nr > 0)
        if not keep.any():
            return None
        p = np.nan_to_num(np.asarray(p1, np.float64)[keep][:, :self.depth], nan=0.0)
        row = np.empty((int(keep.sum()), 3 + self.depth), np.uint16)
        row[:, 0], row[:, 1], row[:, 2] = np.asarray(slot)[keep], ns[keep], nr[keep]
        row[:, 3:] = np.rint(np.clip(p, 0.0, 1.0) * 65535)
        self.rows.append(len(row))
        self.parts.append(row.tobytes())
        return self.flush() if len(self.rows) >= self.every else None

    def flush(self) -> str | None:
        if not self.rows:
            return None
        import base64
        import zlib

        head = json.dumps({"depth": self.depth, "rows": self.rows}).encode()
        blob = len(head).to_bytes(4, "little") + head + b"".join(self.parts)
        self.rows, self.parts = [], []
        return TRACE_PREFIX + base64.b64encode(zlib.compress(blob, 6)).decode()


def read_trace(lines):
    """Iterate (step) arrays [n, 3 + D] uint16 from log lines (see TraceWriter); other lines are skipped."""
    import base64
    import zlib

    import numpy as np

    for line in lines:
        i = line.find(TRACE_PREFIX)
        if i < 0:
            continue
        blob = zlib.decompress(base64.b64decode(line[i + len(TRACE_PREFIX):].strip()))
        h = int.from_bytes(blob[:4], "little")
        head = json.loads(blob[4:4 + h])
        data = np.frombuffer(blob[4 + h:], np.uint16).reshape(-1, 3 + head["depth"])
        o = 0
        for n in head["rows"]:
            yield data[o:o + n]
            o += n


def rank_bucket(rank: int) -> str:
    """1-based rank among the draft's top-8 (0 = not in the top 8) -> histogram key."""
    if rank == 1:
        return "1"
    if rank == 2:
        return "2"
    if 3 <= rank <= 4:
        return "3-4"
    if 5 <= rank <= 8:
        return "5-8"
    return ">8"


class SpecStats:
    """Cumulative counters over (request, step) pairs that verified >= 1 draft token. ``depth`` = max drafts."""

    def __init__(self, depth: int):
        import numpy as np

        self.np = np
        self.depth = D = int(depth)
        self.steps = 0                      # engine steps with >= 1 drafted request
        self.req_steps = 0                  # (request, step) pairs with >= 1 draft token
        self.drafted = 0                    # draft tokens verified
        self.accepted = 0                   # draft tokens accepted
        self.accept_len = np.zeros(D + 1, np.int64)       # accepted length a in 0..D
        self.num_drafts = np.zeros(D + 1, np.int64)       # drafts n in 0..D (0 never counted)
        self.first_reject = np.zeros(D, np.int64)         # depth of the first rejection, 0-based
        self.all_accepted = 0
        self.depth_offered = np.zeros(D, np.int64)        # n > j
        self.depth_reached = np.zeros(D, np.int64)        # n > j and a >= j (depth j was actually judged)
        self.depth_accepted = np.zeros(D, np.int64)       # a > j
        self.rank = np.zeros(len(RANK_BUCKETS), np.int64)             # target token's rank at the first rejection
        self.rank_by_depth = np.zeros((D, len(RANK_BUCKETS)), np.int64)
        self.rank_na = 0                   # first rejections without draft candidates (stats buffers unavailable)
        self.draft_mismatch = 0            # rank-1 candidate != the verified draft token (should stay 0)
        self.p1_sum = {"accepted": 0.0, "rejected": 0.0}
        self.p1_n = {"accepted": 0, "rejected": 0}
        self.p1_hist = {"accepted": np.zeros(P1_BINS, np.int64), "rejected": np.zeros(P1_BINS, np.int64)}
        self.p1_depth_sum = {"accepted": np.zeros(D), "rejected": np.zeros(D)}
        self.p1_depth_n = {"accepted": np.zeros(D, np.int64), "rejected": np.zeros(D, np.int64)}

    def _p1(self, key: str, vals, depths) -> None:
        np = self.np
        ok = np.isfinite(vals)
        vals, depths = vals[ok], depths[ok]
        self.p1_sum[key] += float(vals.sum())
        self.p1_n[key] += int(vals.size)
        b = np.clip((vals * P1_BINS).astype(np.int64), 0, P1_BINS - 1)
        self.p1_hist[key] += np.bincount(b, minlength=P1_BINS)
        self.p1_depth_sum[key] += np.bincount(depths, weights=vals, minlength=self.depth)[:self.depth]
        self.p1_depth_n[key] += np.bincount(depths, minlength=self.depth)[:self.depth]

    def add(self, ns, nr, tgt=None, cand=None, dtok=None, p1=None) -> int:
        """One engine step. Per batch row: ns = num_sampled, nr = num_rejected (rejection sampler), tgt = sampled
        token at depth a, dtok = verified draft token at depth a, cand [n, 8] = draft top-8 ids at depth a (-1 =
        none), p1 [n, depth] = draft rank-1 probability per depth (NaN = unknown). Returns drafted rows counted."""
        np = self.np
        D = self.depth
        ns = np.asarray(ns, np.int64).reshape(-1)
        nr = np.asarray(nr, np.int64).reshape(-1)
        a = ns - 1
        n = a + nr
        keep = (ns > 0) & (n > 0)
        if not keep.any():
            return 0
        a, n = a[keep], np.minimum(n[keep], D)
        a = np.minimum(a, n)
        rows = int(keep.sum())
        self.steps += 1
        self.req_steps += rows
        self.drafted += int(n.sum())
        self.accepted += int(a.sum())
        self.accept_len += np.bincount(a, minlength=D + 1)[:D + 1]
        self.num_drafts += np.bincount(n, minlength=D + 1)[:D + 1]
        rej = a < n
        self.first_reject += np.bincount(a[rej], minlength=D)[:D]
        self.all_accepted += int((~rej).sum())
        j = np.arange(D)[None, :]
        self.depth_offered += (n[:, None] > j).sum(0)
        self.depth_reached += ((n[:, None] > j) & (a[:, None] >= j)).sum(0)
        self.depth_accepted += (a[:, None] > j).sum(0)
        if cand is not None and tgt is not None:
            cand = np.asarray(cand, np.int64).reshape(len(keep), -1)[keep]
            tgt = np.asarray(tgt, np.int64).reshape(-1)[keep]
            have = cand[:, 0] >= 0
            r_rows = rej & have
            self.rank_na += int((rej & ~have).sum())
            if r_rows.any():
                c, t, d = cand[r_rows], tgt[r_rows], a[r_rows]
                match = (c == t[:, None]) & (c >= 0)
                rank = np.where(match.any(1), match.argmax(1) + 1, 0)
                bucket = np.select([rank == 1, rank == 2, (rank >= 3) & (rank <= 4), (rank >= 5) & (rank <= 8)],
                                   [0, 1, 2, 3], 4)
                self.rank += np.bincount(bucket, minlength=len(RANK_BUCKETS))
                np.add.at(self.rank_by_depth, (d, bucket), 1)
                if dtok is not None:
                    dt = np.asarray(dtok, np.int64).reshape(-1)[keep][r_rows]
                    self.draft_mismatch += int((c[:, 0] != dt).sum())
        if p1 is not None:
            p1 = np.asarray(p1, np.float64).reshape(len(keep), -1)[keep][:, :D]
            dd = np.broadcast_to(np.arange(p1.shape[1])[None, :], p1.shape)
            acc_mask = dd < a[:, None]
            self._p1("accepted", p1[acc_mask], dd[acc_mask])
            if rej.any():
                rr = np.nonzero(rej)[0]
                self._p1("rejected", p1[rr, a[rr]], a[rr])
        return rows

    def snapshot(self, final: bool = False) -> dict:
        def mean(k):
            return self.p1_sum[k] / self.p1_n[k] if self.p1_n[k] else None

        def by_depth(k):
            s, c = self.p1_depth_sum[k], self.p1_depth_n[k]
            return [round(float(x) / int(y), 5) if y else None for x, y in zip(s, c)]

        return {
            "v": 1, "final": bool(final), "max_depth": self.depth, "steps": self.steps, "req_steps": self.req_steps,
            "drafted": self.drafted, "accepted": self.accepted,
            "accept_len_hist": self.accept_len.tolist(), "num_drafts_hist": self.num_drafts.tolist(),
            "first_reject_hist": self.first_reject.tolist(), "all_accepted": self.all_accepted,
            "depth_offered": self.depth_offered.tolist(), "depth_reached": self.depth_reached.tolist(),
            "depth_accepted": self.depth_accepted.tolist(),
            "rank_buckets": list(RANK_BUCKETS), "rank_hist": self.rank.tolist(),
            "rank_by_depth": self.rank_by_depth.tolist(), "rank_na": self.rank_na,
            "draft_mismatch": self.draft_mismatch,
            "p1_mean_accepted": mean("accepted"), "p1_mean_rejected": mean("rejected"),
            "p1_n": dict(self.p1_n), "p1_hist": {k: v.tolist() for k, v in self.p1_hist.items()},
            "p1_by_depth": {k: by_depth(k) for k in ("accepted", "rejected")},
            "p1_depth_n": {k: v.tolist() for k, v in self.p1_depth_n.items()},
        }


def format_line(snap: dict) -> str:
    return LOG_PREFIX + json.dumps(snap, separators=(",", ":"), sort_keys=True)


# ----------------------------------------------------------------------------------------------- torch runtime
class Collector:
    """Lives in the engine (worker) process; driven by ``hook``. GPU work: a few gathers + one async D2H per step."""

    def __init__(self, runner):
        import torch

        self.torch = torch
        spec = runner.speculator
        self.depth = int(spec.num_speculative_steps)
        self.rows = int(runner.max_num_reqs)
        self.device = runner.device
        self.every = requested_every()
        self.stats = SpecStats(self.depth)
        self.lock = threading.Lock()
        self.dhq = getattr(getattr(spec, "model", None), "_g4_dhq", None)
        step = getattr(spec, "current_draft_step", None)
        self.dstats = None
        if self.dhq is not None and step is not None and hasattr(self.dhq, "enable_stats"):
            st = self.dhq.stats   # tree_spec may have bound its (shallower) buffers: share them, never replace them
            if st is None or st["rows"] < self.rows or st["topn"] < TOPN:
                st = self.dhq.enable_stats(step, max(self.rows, int(spec.max_num_reqs)), self.depth, TOPN)
            self.dstats = st
            self.depth = min(self.depth, int(st["depth"]))
            self.stats = SpecStats(self.depth)
        else:
            logger.warning("%s: no mtp_draft_head_q runtime (G4_DRAFT_HEAD_Q unset or not Gemma4 MTP); recording "
                           "acceptance histograms only, no draft candidates / probabilities", NAME)
        dev = self.device
        self.slot_ids = torch.full((self.rows, self.depth, TOPN), -1, dtype=torch.int32, device=dev)
        self.slot_p1 = torch.full((self.rows, self.depth), float("nan"), dtype=torch.float32, device=dev)
        pin = torch.device(dev).type == "cuda"
        self.h_int = torch.zeros((self.rows, 4 + TOPN), dtype=torch.int64, pin_memory=pin)
        self.h_p1 = torch.zeros((self.rows, self.depth), dtype=torch.float32, pin_memory=pin)
        self.event = torch.cuda.Event() if pin else None
        self.trace = TraceWriter(self.depth) if trace_requested() and self.dstats is not None else None
        self.h_slot = None          # request slots of the pending rows (host array; trace only)
        self.pending = 0            # rows waiting in the pinned buffers
        self.last_step_t = time.monotonic()
        self.dirty = False          # counters changed since the last log line
        self.done = False
        self.thread = threading.Thread(target=self._idle_loop, name="g4-spec-stats", daemon=True)
        self.thread.start()
        atexit.register(self.final)
        logger.info("%s: on (depth %d, %d slots, top-%d candidates %s, log every %d steps)", NAME, self.depth,
                    self.rows, TOPN, "on" if self.dstats is not None else "off", self.every)

    # -- host side
    def _drain(self) -> None:
        """Fold the pinned buffers of the previous step into the counters (caller holds the lock)."""
        if not self.pending:
            return
        if self.event is not None:
            self.event.synchronize()
        n = self.pending
        self.pending = 0
        hi = self.h_int[:n].numpy()
        have = self.dstats is not None
        rows = self.stats.add(hi[:, 0], hi[:, 1], tgt=hi[:, 2], cand=hi[:, 4:] if have else None, dtok=hi[:, 3],
                              p1=self.h_p1[:n].numpy() if have else None)
        if self.trace is not None and self.h_slot is not None:
            line = self.trace.add(self.h_slot[:n], hi[:, 0], hi[:, 1], self.h_p1[:n].numpy())
            if line:
                logger.info("%s", line)
        if rows:
            self.dirty = True
            if self.stats.steps % self.every == 0:
                self._log(False)

    def _log(self, final: bool) -> None:
        line = self.trace.flush() if self.trace is not None else None
        if line:
            logger.info("%s", line)
        logger.info("%s", format_line(self.stats.snapshot(final)))
        self.dirty = False

    def _idle_loop(self) -> None:
        if self.event is not None:   # event.synchronize from this thread: make the engine's device current
            self.torch.cuda.set_device(self.device)
        while not self.done:
            time.sleep(0.5)
            try:
                with self.lock:
                    if (self.pending or self.dirty) and time.monotonic() - self.last_step_t > IDLE_FLUSH_S:
                        self._drain()
                        if self.dirty:
                            self._log(False)
            except Exception as e:  # noqa: BLE001
                logger.warning("%s: idle flush failed: %r", NAME, e)

    def final(self) -> None:
        with self.lock:
            if self.done:
                return
            self.done = True
            try:
                self._drain()
            except Exception as e:  # noqa: BLE001 - e.g. CUDA already torn down at interpreter exit
                logger.warning("%s: last step dropped at shutdown: %r", NAME, e)
            self._log(True)

    # -- device side
    def verify(self, draft_tokens, input_batch, sampler_output, num_sampled, num_rejected) -> None:
        """``draft_tokens``: the runner's req_states.draft_tokens [slots, depth] (still this step's drafts)."""
        torch = self.torch
        with self.lock:
            self.last_step_t = time.monotonic()
            self._drain()
            n = int(input_batch.num_reqs)
            if n == 0 or not getattr(input_batch, "num_draft_tokens", 0) or self.done:
                return
            n = min(n, self.rows)
            idx = input_batch.idx_mapping[:n].long()
            sampled = sampler_output.sampled_token_ids[:n]
            ns = num_sampled[:n].long()
            nr = num_rejected[:n].long()
            a = (ns - 1).clamp(min=0)
            tgt = sampled.gather(1, a.clamp(max=sampled.shape[1] - 1)[:, None]).long()
            dep = a.clamp(max=self.depth - 1)
            dtok = draft_tokens[idx, dep.clamp(max=draft_tokens.shape[1] - 1)][:, None].long()
            cand = self.slot_ids[idx, dep].long()
            out = torch.cat([ns[:, None], nr[:, None], tgt, dtok, cand], 1)
            self.h_int[:n].copy_(out, non_blocking=True)
            if self.dstats is not None:
                self.h_p1[:n].copy_(self.slot_p1[idx], non_blocking=True)
            if self.event is not None:
                self.event.record()
            if self.trace is not None:
                import numpy as np

                self.h_slot = np.array(input_batch.idx_mapping_np[:n], np.int64)
            self.pending = n

    def proposed(self, input_batch) -> None:
        if self.dstats is None:
            return
        n = min(int(input_batch.num_reqs), self.rows)
        if n == 0:
            return
        idx = input_batch.idx_mapping[:n]
        self.slot_ids[idx] = self.dstats["ids"][:n, :self.depth]
        self.slot_p1[idx] = self.dstats["p1"][:n, :self.depth]


_STATE: dict = {"collector": None, "disabled": False}


def hook(event: str, runner, *args) -> None:
    """Entry point of the patched runner's ``_g4_ss_hook``. Never raises."""
    if _STATE["disabled"]:
        return
    try:
        col = _STATE["collector"]
        if event == "bind":
            if getattr(runner, "speculator", None) is None or getattr(runner.speculator, "num_speculative_steps", 0) < 1:
                logger.warning("%s: %s=1 but no draft-model speculator; inactive", NAME, ENV)
                _STATE["disabled"] = True
                return
            _STATE["collector"] = Collector(runner)
            return
        if col is None:
            return
        if event == "verify":
            col.verify(runner.req_states.draft_tokens, *args)
        elif event == "proposed":
            col.proposed(*args)
        elif event == "shutdown":
            col.final()
    except Exception as e:  # noqa: BLE001 - statistics must never fail a serving step
        _STATE["disabled"] = True
        logger.exception("%s: disabled after an error in %r: %r", NAME, event, e)
