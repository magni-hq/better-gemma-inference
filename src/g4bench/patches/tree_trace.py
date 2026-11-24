"""Measurement runtime for tree_spec: what would a batch-global node budget accept? (D-152; not an image patch itself.)

``G4_TREE_TRACE = "policy:offset:lo-hi"`` (policy ``equal`` | ``global``). tree_spec loads this file when it is set. The
run verifies LARGE dynamic trees (node budgets lo..hi, e.g. 56-59) but accepts only what a policy with small budgets
would have accepted, so every step starts where that policy would have started (no off-policy state bias):

  * equal: every request keeps its best ``N - offset`` nodes (56 - 32 = 24, ...);
  * global: the step's requests share sum(N - offset) nodes, the best of the batch by path probability (cumulative
    draft log-prob), at most N each.

The best-n nodes of a tree are a prefix of its score order and closed under ancestors (a child never outscores its
parent), so a policy that gives a request n nodes accepts exactly the path nodes of rank < n. Truncating the accepted
path keeps the sampled tokens right: the token after the last kept node is the target's argmax there. Outputs stay
greedy. Each verified step logs slot, N, accepted length of the full tree and of the policy, the ranks of the path
nodes and the node scores in rank order (``g4bench tree_trace:`` + base64 of zlib). One device sync per step: timings
of such a run mean nothing.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import zlib

ENV = "G4_TREE_TRACE"
PREFIX = "g4bench tree_trace: "
PATH_LOG = 28
FLUSH_STEPS = 32
logger = logging.getLogger("vllm.g4patch.tree_trace")


def parse(raw: str):
    policy, off, rng = raw.strip().split(":")
    lo, hi = (int(x) for x in rng.split("-"))
    if policy not in ("equal", "global") or not 0 < int(off) < lo <= hi:
        raise ValueError(f"{ENV}={raw!r}: want equal|global:offset:lo-hi with offset < lo")
    return policy, int(off), lo, hi


def equal_counts(base):
    return base


def global_counts(scores, base, cap):
    """Nodes per request: the sum(base) best scores of the batch. scores fp32 [R, n] in rank order (descending, -inf =
    no node), base / cap int [R] (cap 0 = request outside the policy)."""
    import torch

    R, n = scores.shape
    j = torch.arange(n, device=scores.device)[None, :]
    s = scores.masked_fill(j >= cap[:, None], float("-inf"))
    total = min(int(base.sum()), int(cap.sum()))
    win = s.flatten().topk(total).indices
    mask = torch.zeros(R * n, dtype=torch.int64, device=scores.device).index_fill_(0, win, 1)
    return mask.view(R, n).sum(1)


def policy_accept(ranks, acc, counts):
    """Accepted length when request r keeps its counts[r] best nodes. ranks int [R, W]: rank of path node k at column
    k (k = 1..acc); acc int [R]."""
    import torch

    k = torch.arange(ranks.shape[1], device=ranks.device)[None, :]
    return ((ranks < counts[:, None]) & (k >= 1) & (k <= acc[:, None])).long().cumsum(1)[:, -1]


def encode(slots, n, a_full, a_pol, ranks, scores) -> bytes:
    import numpy as np

    R, w = ranks.shape[0], PATH_LOG
    head = np.zeros((R, 4 + w), np.uint16)
    head[:, 0], head[:, 1], head[:, 2], head[:, 3] = slots, n, a_full, a_pol
    head[:, 4:] = 65535
    m = min(w, ranks.shape[1] - 1)
    r = np.where(np.arange(1, m + 1)[None, :] <= np.asarray(a_full)[:, None], ranks[:, 1:1 + m], 65535)
    head[:, 4:4 + m] = r
    return head.tobytes() + np.asarray(scores, np.float16).tobytes()


def read(lines):
    """Iterate steps from log lines: dict(slot, n, a_full, a_pol [R], ranks [R, PATH_LOG], scores [R, nmax])."""
    import numpy as np

    for line in lines:
        i = line.find(PREFIX)
        if i < 0 or line[i + len(PREFIX):].startswith("on ("):
            continue
        blob = zlib.decompress(base64.b64decode(line[i + len(PREFIX):].strip()))
        h = int.from_bytes(blob[:4], "little")
        meta = json.loads(blob[4:4 + h])
        o = 4 + h
        for R in meta["rows"]:
            c = 4 + PATH_LOG
            head = np.frombuffer(blob, np.uint16, R * c, o).reshape(R, c)
            o += R * c * 2
            sc = np.frombuffer(blob, np.float16, R * meta["nmax"], o).reshape(R, -1)
            o += R * meta["nmax"] * 2
            yield dict(slot=head[:, 0].astype(int), n=head[:, 1].astype(int), a_full=head[:, 2].astype(int),
                       a_pol=head[:, 3].astype(int), ranks=head[:, 4:].astype(int), scores=sc.astype(np.float64))


class Trace:
    def __init__(self, raw: str):
        self.policy, self.off, self.lo, self.hi = parse(raw)
        self.rows, self.parts = [], []

    def bind(self, max_tree_reqs: int, nmax: int, slots: int, dev) -> None:
        import atexit

        import torch

        self.nmax = nmax
        self.sel_rank = torch.zeros((max_tree_reqs, nmax + 1), dtype=torch.int64, device=dev)
        self.sel_score = torch.full((max_tree_reqs, nmax), float("-inf"), dtype=torch.float32, device=dev)
        self.rank_s = torch.zeros((slots, nmax + 1), dtype=torch.int64, device=dev)
        self.score_s = torch.full((slots, nmax), float("-inf"), dtype=torch.float32, device=dev)
        atexit.register(self.flush)
        logger.info("g4bench tree_trace: on (policy %s, offset %d, budgets %d-%d)", self.policy, self.off, self.lo,
                    self.hi)

    # inside the captured draft graph
    def select(self, vals, order, R: int, N: int) -> None:
        self.sel_rank[:R, 0] = -1
        self.sel_rank[:R, 1:N + 1] = order
        self.sel_score[:R, :N] = vals
        if N < self.nmax:
            self.sel_score[:R, N:] = float("-inf")

    def proposed(self, slots, n: int, N: int) -> None:
        self.rank_s[slots, :N + 1] = self.sel_rank[:n, :N + 1]
        self.score_s[slots] = self.sel_score[:n]

    def truncate(self, slots, slots_np, ns_np, path, acc, num_sampled):
        """(acc, num_sampled) of the policy for the leading tree rows (ns_np = their node budgets, 0 = not a tree)."""
        import numpy as np
        import torch

        n_d = len(ns_np)
        on = (ns_np >= self.lo) & (ns_np <= self.hi)
        if not on.any():
            return acc, num_sampled
        dev = acc.device
        cap_np = np.where(on, ns_np, 0).astype(np.int64)
        base_np = np.where(on, ns_np - self.off, 0).astype(np.int64)
        cap, base = torch.from_numpy(cap_np).to(dev), torch.from_numpy(base_np).to(dev)
        sl = slots[:n_d].long()
        scores = self.score_s[sl]
        ranks = self.rank_s[sl].gather(1, path[:n_d].long().clamp(max=self.nmax))
        counts = base if self.policy == "equal" else global_counts(scores, base, cap)
        a = acc[:n_d].long()
        pol = torch.where(cap > 0, policy_accept(ranks, a, counts), a)
        self._log(slots_np[:n_d], ns_np, a, pol, ranks, scores, on)
        acc, num_sampled = acc.clone(), num_sampled.clone()
        acc[:n_d] = pol.to(acc.dtype)
        num_sampled[:n_d] = torch.where(cap > 0, pol + 1, num_sampled[:n_d].long()).to(num_sampled.dtype)
        return acc, num_sampled

    def _log(self, slots, ns, a, pol, ranks, scores, on) -> None:
        self.rows.append(int(on.sum()))
        self.parts.append(encode(slots[on], ns[on], a.cpu().numpy()[on], pol.cpu().numpy()[on],
                                 ranks.cpu().numpy()[on], scores.cpu().numpy()[on]))
        if len(self.rows) >= FLUSH_STEPS:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        head = json.dumps({"rows": self.rows, "nmax": self.nmax}).encode()
        blob = len(head).to_bytes(4, "little") + head + b"".join(self.parts)
        self.rows, self.parts = [], []
        logger.info("%s", PREFIX + base64.b64encode(zlib.compress(blob, 6)).decode())


def from_env(environ=None):
    raw = (os.environ if environ is None else environ).get(ENV, "").strip()
    return Trace(raw) if raw else None
