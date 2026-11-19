"""Tree speculative decoding: the host/torch reference math (no Triton, runs on CPU).

Design: docs/tree_spec_design.md. Everything here is the reference the GPU kernels and the Phase 2 engine code are
checked against (tests/test_tree_spec.py).

Tree of one request in one verify step (T <= MAX_NODES nodes):
  node 0     the root: the request's last sampled token (vLLM's "bonus"/last_sampled token, whose KV is not yet in
             the cache - exactly query row 0 of today's chain verify),
  node i>0   a draft token; parent[i] < i (topological order), depth[i] = depth[parent[i]] + 1, depth[0] = 0,
             siblings carry distinct tokens (so the acceptance walk is deterministic).
Verify layout (committed context ctx = num_computed_tokens = KV tokens before the step):
  query row i  = node i, token id tokens[i]
  KV slot      = ctx + i        (vLLM's slot mapping is computed from this INDEX position)
  RoPE position= ctx + depth[i] (what the model sees; also what the sliding window is measured in)
  attention    = committed keys [0, ctx) (causal is automatic: every node's position >= ctx; window by position)
                 + tree keys ctx + k for every ancestor k of i (including k = i and the root k = 0).
Chain-first order: nodes 1..D are the draft's top-1 chain (exactly today's chain), so a chain-prefix acceptance
needs no KV moves; other nodes follow in breadth-first order.

Greedy acceptance: walk from the root; at node v the target's argmax t_v is the next output token; continue into
the child of v whose token == t_v; stop when there is none. Emitted tokens = tokens of the accepted path nodes 1..a
followed by t at the last accepted node (the bonus) - a + 1 tokens, the same count convention as vLLM
(num_sampled = a + 1, num_rejected = (T - 1) - a, num_computed_tokens += T - num_rejected = a + 1).
KV compaction: the accepted path nodes p_0 = 0 < p_1 < ... < p_a move from slots ctx + p_k to ctx + k (k >= 1;
p_k == k needs no copy). In place, in increasing k: p_k >= k, so a destination is never a later move's source
that has not been read yet (see compact_in_place_reference).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

try:
    import torch
except Exception:  # noqa: BLE001
    torch = None

MAX_NODES = 128      # ancestor bitmask = 4 x int32 words per node
MASK_WORDS = 4


# ----------------------------------------------------------------------------------------------- representation
@dataclass
class Tree:
    """One request's speculation tree; node 0 is the root (last sampled token)."""
    tokens: list[int]
    parent: list[int]
    # optional per-node draft score (cumulative log-probability under the draft); root 0.0
    score: list[float] = field(default_factory=list)

    def __post_init__(self):
        if not self.score:
            self.score = [0.0] * len(self.tokens)
        self.validate()

    @property
    def n(self) -> int:
        return len(self.tokens)

    @property
    def depth(self) -> list[int]:
        d = [0] * self.n
        for i in range(1, self.n):
            d[i] = d[self.parent[i]] + 1
        return d

    def children(self, v: int) -> list[int]:
        return [i for i in range(v + 1, self.n) if self.parent[i] == v]

    def validate(self) -> None:
        n = len(self.tokens)
        if not (1 <= n <= MAX_NODES):
            raise ValueError(f"tree has {n} nodes; 1..{MAX_NODES} supported")
        if len(self.parent) != n or len(self.score) != n:
            raise ValueError("tokens / parent / score lengths differ")
        if self.parent[0] != -1:
            raise ValueError("node 0 must be the root (parent -1)")
        seen = set()
        for i in range(1, n):
            p = self.parent[i]
            if not (0 <= p < i):
                raise ValueError(f"node {i}: parent {p} is not an earlier node (topological order required)")
            key = (p, self.tokens[i])
            if key in seen:
                raise ValueError(f"node {i}: duplicate sibling token {self.tokens[i]} under parent {p}")
            seen.add(key)

    def ancestors(self, i: int) -> list[int]:
        """Ancestors of i including i itself and the root, root first."""
        out = []
        while i != -1:
            out.append(i)
            i = self.parent[i]
        return out[::-1]

    def path_tokens(self, i: int) -> list[int]:
        """Draft tokens on the path root -> i, excluding the root."""
        return [self.tokens[k] for k in self.ancestors(i)[1:]]


def chain_tree(root_token: int, drafts: list[int]) -> Tree:
    """Today's chain speculation as a tree: node i's parent is node i - 1."""
    toks = [root_token] + list(drafts)
    return Tree(toks, [-1] + list(range(len(drafts))))


def ancestor_mask_words(tree: Tree, words: int = MASK_WORDS) -> list[list[int]]:
    """Per node, the ancestor set (incl. self) as `words` signed int32 words, bit k of word k // 32 = node k."""
    if tree.n > 32 * words:
        raise ValueError(f"{tree.n} nodes do not fit {words} mask words")
    out = []
    for i in range(tree.n):
        w = [0] * words
        for k in tree.ancestors(i):
            w[k // 32] |= 1 << (k % 32)
        out.append([x - (1 << 32) if x >= (1 << 31) else x for x in w])  # as int32
    return out


def mask_bit(words_row, k: int) -> bool:
    return bool((words_row[k // 32] >> (k % 32)) & 1)


def verify_layout(tree: Tree, ctx: int) -> dict:
    """Per query row: KV slot index, RoPE position, token id (see module doc)."""
    d = tree.depth
    return {"slot_index": [ctx + i for i in range(tree.n)], "position": [ctx + x for x in d],
            "input_ids": list(tree.tokens), "seq_len": ctx + tree.n}


# ----------------------------------------------------------------------------------------------- tree builders
def reorder_chain_first(tree: Tree) -> tuple[Tree, list[int]]:
    """Renumber so the top-1 chain (repeatedly the child with the best score, ties -> lowest index) is nodes 1..D
    and the rest follow breadth-first (parents before children). Returns (new tree, old index of each new node)."""
    kids = [[] for _ in range(tree.n)]
    for i in range(1, tree.n):
        kids[tree.parent[i]].append(i)
    chain = [0]
    while kids[chain[-1]]:
        chain.append(max(kids[chain[-1]], key=lambda c: (tree.score[c], -c)))
    in_chain = set(chain)
    rest = sorted((i for i in range(tree.n) if i not in in_chain), key=lambda i: (tree.depth[i], i))
    order = chain + rest
    new_of = {old: new for new, old in enumerate(order)}
    parent = [-1] + [new_of[tree.parent[old]] for old in order[1:]]
    t = Tree([tree.tokens[o] for o in order], parent, [tree.score[o] for o in order])
    return t, order


def static_template(depth: int, side_len: int, max_nodes: int = MAX_NODES) -> list[tuple[int, int]]:
    """Static tree shape: the top-1 chain of `depth`, plus at every depth d0 the rank-2 sibling of the chain node
    with a top-1 side chain of `side_len` under it (the shape simulated after D-110), cut at `depth` (no extra
    draft passes) and at `max_nodes` nodes including the root.
    Returns, per non-root node in chain-first order (chain = nodes 1..depth, then breadth-first), (parent index,
    rank in the parent's draft distribution: 0 = top-1, 1 = top-2). Node k + 1 is entry k (the root is node 0)."""
    out = [(d - 1, 0) for d in range(1, depth + 1)]  # chain: node d at depth d, parent d - 1
    side = sorted((d0 + s, d0, s) for d0 in range(1, depth + 1) for s in range(side_len + 1) if d0 + s <= depth)
    index = {}
    for _, d0, s in side:  # breadth-first: a side node's parent (one level up) is always placed earlier
        if len(out) >= max_nodes - 1:
            break
        out.append((d0 - 1, 1) if s == 0 else (index[(d0, s - 1)], 0))
        index[(d0, s)] = len(out)
    return out[: max_nodes - 1]


def tree_from_template(root_token: int, template: list[tuple[int, int]], draft_topk) -> Tree:
    """Instantiate a static template: draft_topk(path_tokens) -> list of (token, logprob) sorted best first, for
    the distribution after that path (path = draft tokens from the root, excluding the root token)."""
    toks, parent, score = [root_token], [-1], [0.0]
    cache = {}
    for p, rank in template:
        key = tuple(toks[k] for k in _anc(parent, p)[1:])
        if key not in cache:
            cache[key] = draft_topk(list(key))
        tok, lp = cache[key][rank]
        toks.append(tok)
        parent.append(p)
        score.append(score[p] + lp)
    return Tree(toks, parent, score)


def _anc(parent: list[int], i: int) -> list[int]:
    out = []
    while i != -1:
        out.append(i)
        i = parent[i]
    return out[::-1]


def eagle2_tree(root_token: int, draft_topk, beam: int = 4, topk: int = 4, passes: int = 12,
                budget: int = 64) -> Tree:
    """EAGLE-2-style dynamic tree. Pass 0 expands the root; pass p expands the `beam` best nodes (cumulative draft
    log-probability) among those created in pass p - 1, each with its `topk` best children. Then the `budget` - 1
    best non-root candidates by cumulative score are kept (ancestor-closed: a child never scores above its parent;
    ties keep the shallower/earlier node), and the tree is renumbered chain-first.
    draft_topk(path_tokens) -> [(token, logprob), ...] best first (logprob <= 0)."""
    toks, parent, score, depth = [root_token], [-1], [0.0], [0]
    layer = [0]
    for _ in range(passes):
        new = []
        for v in layer:
            path = [toks[k] for k in _anc(parent, v)[1:]]
            for tok, lp in draft_topk(path)[:topk]:
                toks.append(tok)
                parent.append(v)
                score.append(score[v] + float(lp))
                depth.append(depth[v] + 1)
                new.append(len(toks) - 1)
        if not new:
            break
        layer = heapq.nlargest(beam, new, key=lambda i: (score[i], -depth[i], -i))
    cand = sorted(range(1, len(toks)), key=lambda i: (-score[i], depth[i], i))[: budget - 1]
    keep = {0}
    for i in cand:  # ancestor closure (only ever adds when scores tie; keeps the tree valid regardless)
        keep.update(_anc(parent, i))
    while len(keep) > budget:  # closure overflow (ties): drop the worst leaves
        leaves = [i for i in keep if i != 0 and not any(parent[j] == i for j in keep)]
        keep.discard(min(leaves, key=lambda i: (score[i], -depth[i], -i)))
    order = sorted(keep)
    new_of = {o: k for k, o in enumerate(order)}
    t = Tree([toks[o] for o in order], [-1] + [new_of[parent[o]] for o in order[1:]], [score[o] for o in order])
    return reorder_chain_first(t)[0]


# ----------------------------------------------------------------------------------------------- acceptance
def accept_greedy(tree: Tree, target_argmax: list[int]) -> tuple[list[int], list[int]]:
    """Greedy tree acceptance. target_argmax[i] = the target's argmax token at node i's query row.
    Returns (path node indices [0, p_1, ..., p_a], emitted tokens [tokens[p_1], ..., tokens[p_a], bonus])."""
    kids = {}
    for i in range(1, tree.n):
        kids[(tree.parent[i], tree.tokens[i])] = i
    path, out = [0], []
    v = 0
    while True:
        t = target_argmax[v]
        out.append(t)
        c = kids.get((v, t))
        if c is None:
            return path, out
        path.append(c)
        v = c


def accept_greedy_batched(tokens, parent, num_nodes, target_argmax, max_depth: int):
    """CUDA-graph-friendly torch form of accept_greedy for R requests padded to T nodes (fixed max_depth loop, no
    host sync). tokens/parent/target_argmax [R, T] int64 (padding parent = -2), num_nodes [R].
    Returns path [R, max_depth + 1] (-1 padded), acc_len [R] (= a), emitted [R, max_depth + 1] (-1 padded)."""
    R, T = tokens.shape
    dev = tokens.device
    ar = torch.arange(T, device=dev)
    valid = ar[None, :] < num_nodes[:, None]
    cur = torch.zeros(R, dtype=torch.long, device=dev)
    active = torch.ones(R, dtype=torch.bool, device=dev)
    path = torch.full((R, max_depth + 1), -1, dtype=torch.long, device=dev)
    emitted = torch.full((R, max_depth + 1), -1, dtype=torch.long, device=dev)
    path[:, 0] = 0
    acc = torch.zeros(R, dtype=torch.long, device=dev)
    rows = torch.arange(R, device=dev)
    for step in range(max_depth + 1):
        t = target_argmax[rows, cur]
        emitted[:, step] = torch.where(active, t, emitted[:, step])
        if step == max_depth:
            break
        match = valid & (parent == cur[:, None]) & (tokens == t[:, None]) & active[:, None]
        found = match.any(dim=1)
        nxt = torch.where(match, ar[None, :], T).min(dim=1).values.clamp(max=T - 1)
        active = active & found
        cur = torch.where(active, nxt, cur)
        path[:, step + 1] = torch.where(active, cur, path[:, step + 1])
        acc = acc + active.long()
    return path, acc, emitted


# ----------------------------------------------------------------------------------------------- compaction
def compaction_moves(path: list[int], ctx: int) -> list[tuple[int, int]]:
    """(src token index, dst token index) KV moves for an accepted path; identity moves are skipped."""
    return [(ctx + p, ctx + k) for k, p in enumerate(path) if k > 0 and p != k]


def compact_in_place_reference(cache, block_table, ctx: int, path: list[int], block_size: int) -> None:
    """In-place compaction on a paged cache [num_blocks, block_size, ...] (any trailing dims), moves applied in
    increasing k, exactly the order the GPU kernel uses."""
    for src, dst in compaction_moves(path, ctx):
        sb, so = int(block_table[src // block_size]), src % block_size
        db, do = int(block_table[dst // block_size]), dst % block_size
        cache[db, do] = cache[sb, so].clone()


def assert_compaction_safe(path: list[int]) -> None:
    """The in-place order is valid iff no move reads a slot an earlier move already wrote: dst k of move k vs
    src p_m of a later move m > k. p_m >= m > k always holds for a topologically ordered strictly increasing path."""
    for k in range(1, len(path)):
        if path[k] < k or path[k] <= path[k - 1]:
            raise AssertionError(f"path {path} is not strictly increasing with p_k >= k")


# ----------------------------------------------------------------------------------------------- next draft state
def next_draft_state(tree: Tree, path: list[int], emitted: list[int], ctx: int) -> dict:
    """What the draft needs after acceptance: the new tree root is the bonus token, its draft row takes the target
    hidden state of query row path[-1] (the accepted leaf), RoPE position ctx + a, and attends to the compacted
    committed KV [0, ctx + a] (seq_len ctx + a + 1). New num_computed_tokens = ctx + a + 1."""
    a = len(path) - 1
    return {"root_token": emitted[-1], "hidden_row": path[-1], "position": ctx + a, "seq_len": ctx + a + 1,
            "num_computed_tokens": ctx + a + 1, "num_sampled": a + 1, "num_rejected": tree.n - 1 - a}


# ----------------------------------------------------------------------------------------------- tensors
def batch_tensors(trees: list[Tree], ctxs: list[int], device="cpu", words: int = MASK_WORDS) -> dict:
    """Packed per-query-row tensors for the verify kernels (rows of request r are cu_q[r]:cu_q[r+1])."""
    cu, dep, anc, toks, pos, slot = [0], [], [], [], [], []
    for t, c in zip(trees, ctxs):
        cu.append(cu[-1] + t.n)
        d = t.depth
        dep += d
        anc += ancestor_mask_words(t, words)
        toks += t.tokens
        pos += [c + x for x in d]
        slot += [c + i for i in range(t.n)]
    i32 = dict(dtype=torch.int32, device=device)
    return {"cu_q": torch.tensor(cu, **i32), "depth": torch.tensor(dep, **i32),
            "anc": torch.tensor(anc, **i32).reshape(-1, words).contiguous(),
            "input_ids": torch.tensor(toks, dtype=torch.long, device=device),
            "positions": torch.tensor(pos, dtype=torch.long, device=device),
            "slot_index": torch.tensor(slot, dtype=torch.long, device=device),
            "seq_lens": torch.tensor([c + t.n for t, c in zip(trees, ctxs)], **i32),
            "max_nodes": max(t.n for t in trees)}


def synthetic_tree(n: int, depth: int = 12, seed: int = 0, root_token: int = 7) -> Tree:
    """A chain-first tree of exactly n nodes for benchmarks: the top-1 chain of min(depth, n - 1), then rank-2
    siblings with top-1 side chains (static_template) until n nodes, then (if still short) rank-3 siblings."""
    import random
    rnd = random.Random(seed)
    if n <= depth + 1:
        return chain_tree(root_token, [rnd.randrange(1000, 200000) for _ in range(n - 1)])
    side = 1
    tmpl = static_template(depth, side, n)
    while len(tmpl) < n - 1 and side < depth:
        side += 1
        tmpl = static_template(depth, side, n)
    toks, parent = [root_token], [-1]
    used = {}
    for p, rank in tmpl:
        while True:
            t = rnd.randrange(1000, 200000)
            if (p, t) not in used:
                break
        used[(p, t)] = 1
        toks.append(t)
        parent.append(p)
    extra_parent = 0
    while len(toks) < n:  # rank-3 siblings under chain nodes
        while True:
            t = rnd.randrange(1000, 200000)
            if (extra_parent, t) not in used:
                break
        used[(extra_parent, t)] = 1
        toks.append(t)
        parent.append(extra_parent)
        extra_parent = (extra_parent + 1) % (depth + 1)
    return Tree(toks, parent)


__all__ = ["Tree", "chain_tree", "ancestor_mask_words", "mask_bit", "verify_layout", "reorder_chain_first",
           "static_template", "tree_from_template", "eagle2_tree", "accept_greedy", "accept_greedy_batched",
           "compaction_moves", "compact_in_place_reference", "assert_compaction_safe", "next_draft_state",
           "batch_tensors", "synthetic_tree", "MAX_NODES", "MASK_WORDS"]
