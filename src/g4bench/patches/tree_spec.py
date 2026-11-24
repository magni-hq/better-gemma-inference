"""Image patch ``tree_spec``: tree speculative decoding for Gemma 4 + MTP on vLLM v0.33.0 Model Runner V2 (greedy).

Milestone 1 (docs/tree_spec_design.md section 12): the draft's top-1 chain of depth D (12, unchanged draft passes)
plus, at every chain row, the draft's rank-2..k candidates as LEAF siblings (no extra draft rows: the candidates come
from the exact top-32 rescore the ``mtp_draft_head_q`` head already does). N = D * k draft nodes + the root.

Target: ``vllm/v1/worker/gpu/model_runner.py`` (v0.33.0, 2519 lines). This file is ALSO the shared runtime of the
companion patches ``tree_attn`` (triton_attn.py: tree-mask verify attention routing), ``tree_draft`` (target-dependent
AR speculator: draft first row from the accepted leaf) and ``tree_draft_graphs`` (draft decode CUDA graphs for depth
D): each patched file loads it by path (``/opt/g4patches/tree_spec.py``) under one module name, only when
``G4_TREE_BUDGETS`` is set. Unset: nothing is imported and every patched file behaves byte-for-byte as upstream.

Phase 3a (``G4_TREE_SIDE`` = L >= 1): instead of leaves, the rank-2 sibling of every chain node carries a top-1
side chain of length L (cut at depth D and at N nodes). Side nodes need draft rows: every draft pass after the first
runs B = next_pow2(1 + L) rows per request (row 0 the chain, rows 1..L the active side chains, rotating: the side
chain starting at depth d0 lives in row ((d0 - 1) % L) + 1), as B pseudo-requests sharing the request's block-table
row, position and sequence length (Gemma 4 MTP rows are independent and read only the target KV). Candidates for
every row and pass come from the same draft-head stats buffers. Draft decode graphs: per (rows, N), captured by
vLLM's dynamic-SD capture with the budget kept (``tree_draft_graphs``) and dispatched to ``side_decode``.

Env:
  G4_TREE_BUDGETS   comma list of draft-node budgets N (N + 1 <= 128). Leaf mode: each a multiple of D with
                    2 <= N / D <= 8 (k = N / D leaves per chain row). Side mode: N <= the side template's size. A
                    step whose scheduled draft count (vLLM's num_speculative_tokens_per_batch_size table) is one of
                    them proposes a tree instead of an N-deep chain. Other counts (the chain entries of the table)
                    run upstream code.
  G4_TREE_SIDE      L: side-chain length (Phase 3a); unset/0 = leaf mode.
  G4_TREE_SIBS      side mode: sibling ranks per chain node (2 .. sibs + 1), each with a side chain (default 1).
                    Draft rows per request B = 1 + sibs * L.
  G4_TREE_DYN       1 = Phase 3b dynamic tree (EAGLE-2 style; excludes G4_TREE_SIDE): pass 0 (the root row) gives K
                    candidates; each later pass expands the B best nodes created by the previous pass (cumulative
                    draft log-prob from the head's exact rescored top logits: lp_k = val_k - val_1 + log p1 over its
                    top-32 rescore) into K candidates each; the N best of all candidates (ancestor-closed: a child
                    never outscores its parent; a tiny per-depth penalty breaks ties) form the tree. Selection, sort
                    by depth, parent remap and ancestor bitmasks run inside the captured draft graph; the topology goes
                    to per-request-slot device buffers that the next verify gathers on the device.
  G4_TREE_BEAM / G4_TREE_TOPK   B rows per request (default 4) / K candidates per row (default 4, <= 8).
  G4_TREE_MAX_CTX   context gate (default 3072): a propose whose batch has a request with more tokens than this drafts
                    the D-chain and tells the scheduler D drafts, so the next verify is vLLM's plain chain.
  G4_TREE_MID_CTX / G4_TREE_MID_BUDGET   optional: above MID_CTX (and <= MAX_CTX) the next verify uses
                    min(N, MID_BUDGET) drafts: if MID_BUDGET is itself a budget the step proposes that tree (dynamic:
                    the best MID_BUDGET nodes; its draft graphs exist), else a prefix of the N-node tree.
  G4_TREE_DRAFT_ATTN  1 = the draft's attention in multi-row passes runs the tree kernel without tree keys (rows of a
                    request at position p over [0, p], K/V read once per request); unset = vLLM's kernel per row.
  G4_TREE_DEPTH     D, the chain depth = draft passes per tree step (default 12).
  G4_TREE_DEPTHS    "72:20,...": depths of single dynamic-tree budgets (tree_adapt picks the budget; D-149).
  G4_TREE_TRACE     measurement only (tree_trace.py, D-152): verify large dynamic trees, accept what a policy would.
  G4_TREE_ATTN_GLOBAL / G4_TREE_ATTN_SLIDING   verify-attention variant names (kernels/tree_verify_attn.py).
  G4_TREE_SPLITS_GLOBAL / G4_TREE_SPLITS_SLIDING   context split count ("auto" or an int; 1 = DIRECT).
  G4_TREE_MIN_SPLIT_TOKENS   minimum context tokens per split, applied on the device (default 128).
  G4_TREE_LOG_EVERY  tree steps between "g4bench tree_spec:" acceptance log lines (default 200; 0 = off).
  G4_TREE_TVA       layer kinds ("global", "sliding", "1" = both) whose tree verify attention runs the packed-head
                    split-K Gluon kernel (kernels/tree_ctx_attn.py: 64-row Q tiles in shared memory, cp.async KV
                    ring, context splits + tree keys merged in the last-arriving split) instead of the Triton tree
                    kernel; unset = the Triton tree kernel.
  G4_TVA_CHAIN      layer kinds whose CHAIN verify attention (non-tree target steps with 2 <= max q_len <=
                    G4_TVA_CHAIN_MAX_Q (16) and >= G4_TVA_CHAIN_MIN_REQS (4; at 1 request vLLM's split-K is
                    faster) requests) runs the same kernel with the causal mask instead of vLLM's
                    unified_attention; unset = vLLM.
  G4_TVA_VARIANT_GLOBAL / _SLIDING, G4_TVA_SPLITS_GLOBAL / _SLIDING   tva overrides (default: ``tva_default``).
Requires G4_DRAFT_PREFILL_LAST=1 (the 1-row draft prefill path) and G4_DRAFT_HEAD_Q (the candidates); greedy
requests only (a propose with a non-greedy / logprobs / penalties / structured-output request falls back to the
upstream chain for that step).

Data flow per step (line numbers: v0.33.0):
  * ``inputs`` (after ``prepare_attn``, 1865): host decides the step: every request with drafts is a "tree request"
    (they lead the batch, ``sort_batch_req_ids``); the step is tree-routed iff one of them carries a tree (slot flag
    from the propose that made its drafts) or its draft count is a tree budget. Per tree request: depth / parent /
    ancestor bitmask rows (static template for its budget, or a chain) -> persistent device buffers; RoPE positions
    of its rows rewritten from ctx + i to ctx + depth (slot mappings were computed from ctx + i already).
  * attention (``tree_attn``): target layers of tree-routed steps run the tree-mask kernel on the tree requests.
  * ``sample`` (replaces the rejection sampler, 1688): the target argmax of every logits row with vLLM's own greedy
    sampler (``gumbel_sample``, temperature 0 = plain argmax, exactly what non-speculative greedy runs on the same
    logits; Gemma's final softcap is inside compute_logits), then a per-request walk from the root along the child
    whose token equals the argmax -> sampled [R, W], num_sampled = a + 1, num_rejected = T - num_sampled.
  * ``compact`` (after ``sample``, 2202): accepted path nodes' K/V -> contiguous slots ctx..ctx+a, all target layers.
  * draft: ``tree_draft`` points the draft's first row at the accepted leaf (row q0 + p_a, position ctx + a);
    ``draft_steps`` runs D draft passes for a tree propose; ``proposed`` writes the rank-2..k candidates of each
    chain row (``DraftHeadQ`` stats buffers, filled inside the draft graphs) into draft-token columns D..N-1.
CUDA graphs: target FULL decode graphs exist per (batch size, 1 + N) (vLLM's dynamic-SD capture); the tree kernel's
grid depends on (requests, 1 + N) only; capture-time routing uses the shape rule "q_len - 1 is a budget" (real
uniform batches with that q_len are always tree-routed, so replays match). Acceptance / compaction / position
rewrite are fixed-grid launches outside the graphs, like upstream's rejection sampler.
"""

from __future__ import annotations

import logging
import os
import pathlib

NAME = "tree_spec"
MODULE = "vllm"
RELPATH = "v1/worker/gpu/model_runner.py"
MARKER = "# g4bench:tree_spec"
ENV = "G4_TREE_BUDGETS"
RUNTIME_NAME = "g4patch_runtime_tree_spec"
RUNTIME_PATH = str(pathlib.Path(__file__).resolve())
MAX_NODES = 128
MASK_WORDS = 4

# --------------------------------------------------------------------------------------------------- text patch
LOADER_TEMPLATE = """\
_G4_TREE_RUNTIME = {runtime!r}
_G4_TREE = []


def _g4_tree_rt():
    # tree_spec runtime (loaded by path once per process), or None unless {env} is set.
    if not _G4_TREE:
        import os

        mod = None
        if os.environ.get("{env}", "").strip():
            import importlib.util
            import sys

            mod = sys.modules.get("{modname}")
            if mod is None:
                spec = importlib.util.spec_from_file_location("{modname}", _G4_TREE_RUNTIME)
                mod = importlib.util.module_from_spec(spec)
                sys.modules["{modname}"] = mod
                spec.loader.exec_module(mod)
        _G4_TREE.append(mod)
    return _G4_TREE[0]
"""

HELPER_ANCHOR = """\


class GPUModelRunner(LoRAModelRunnerMixin):
"""
HELPER_TEMPLATE = """\


{marker} (g4inference-optimization-lab image patch): tree speculative decoding
# when {env} is set (runtime: {runtime}). Unset: upstream.
{loader}

def _g4_tree_hook(event, *args):
    rt = _g4_tree_rt()
    return None if rt is None else rt.hook(event, *args)
"""

BIND_ANCHOR = """\
                    self.speculator.load_model(self.model)
"""
BIND_ADD = f"""\
                    _g4_tree_hook("bind", self)  {MARKER}
"""

INPUTS_ANCHOR = """\
            block_tables, slot_mappings = self.prepare_attn(input_batch)
"""
INPUTS_ADD = f"""\
            _g4_tree_hook("inputs", self, input_batch)  {MARKER}
"""

SAMPLE_ANCHOR = """\
            assert self.speculator is not None
            sampler_output = self.rejection_sampler(
"""
SAMPLE_NEW = f"""\
            assert self.speculator is not None
            sampler_output = _g4_tree_hook(  {MARKER}
                "sample", self, logits, input_batch, invalid_drafts
            ) or self.rejection_sampler(
"""

COMPACT_ANCHOR = """\
        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states, input_batch, grammar_output
        )
"""
COMPACT_ADD = f"""\
        _g4_tree_hook("compact", self, input_batch, attn_metadata)  {MARKER}
"""

STEPS_ANCHOR = """\
                    num_speculative_tokens=num_spec_tokens,
"""
STEPS_NEW = f"""\
                    num_speculative_tokens=_g4_tree_hook(  {MARKER}
                        "draft_steps", self, input_batch, num_spec_tokens
                    )
                    or num_spec_tokens,
"""

PROPOSED_ANCHOR = """\
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
"""

# How many drafts per request the scheduler is told about (its next verify width): the chain depth for a fallback
# step (long context, ineligible request) so the next verify is a plain chain on vLLM's kernel, a tree prefix for the
# mid-context budget, else unchanged.
HANDLER_ANCHOR = """\
            self.draft_tokens_handler.set_draft_tokens(
                input_batch, draft_tokens[:, :num_spec_tokens]
            )
"""
PROPOSED_ADD = f"""\
            _g4_tree_hook("proposed", self, input_batch, draft_tokens, num_spec_tokens)  {MARKER}
"""


HANDLER_NEW = f"""\
            self.draft_tokens_handler.set_draft_tokens(
                input_batch,
                draft_tokens[  {MARKER}
                    :, : _g4_tree_hook("handler_count", self, num_spec_tokens) or num_spec_tokens
                ],
            )
"""


def loader(runtime_path: str = RUNTIME_PATH) -> str:
    return LOADER_TEMPLATE.format(runtime=runtime_path, env=ENV, modname=RUNTIME_NAME)


def edits(runtime_path: str = RUNTIME_PATH) -> tuple[tuple[str, str], ...]:
    helper = HELPER_TEMPLATE.format(marker=MARKER, env=ENV, runtime=runtime_path, loader=loader(runtime_path))
    return ((HELPER_ANCHOR, helper + HELPER_ANCHOR),
            (BIND_ANCHOR, BIND_ANCHOR + BIND_ADD),
            (INPUTS_ANCHOR, INPUTS_ANCHOR + INPUTS_ADD),
            (SAMPLE_ANCHOR, SAMPLE_NEW),
            (COMPACT_ANCHOR, COMPACT_ANCHOR + COMPACT_ADD),
            (STEPS_ANCHOR, STEPS_NEW),
            (PROPOSED_ANCHOR, PROPOSED_ADD + PROPOSED_ANCHOR),
            (HANDLER_ANCHOR, HANDLER_NEW))


class PatchError(RuntimeError):
    pass


def apply_edits(name: str, marker: str, src: str, eds) -> tuple[str, bool]:
    """Shared by the tree patches: idempotent anchor replacement (exactly-once anchors)."""
    if marker in src:
        for _, new in eds:
            if src.count(new) != 1:
                raise PatchError(f"{name}: file carries the marker but a patched block is missing or duplicated")
        return src, False
    out = src
    for anchor, new in eds:
        n = out.count(anchor)
        if n != 1:
            raise PatchError(f"{name}: anchor found {n} times (expected exactly 1):\n{anchor}")
        out = out.replace(anchor, new, 1)
    return out, True


def patch_text(src: str, runtime_path: str = RUNTIME_PATH) -> tuple[str, bool]:
    return apply_edits(NAME, MARKER, src, edits(runtime_path))


# ------------------------------------------------------------------------------------------------------ config
logger = logging.getLogger("vllm.g4patch." + NAME)
_LOGGED: set = set()


def _once(level: int, key, msg: str, *args) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.log(level, msg, *args)


class TreeConfig:
    def __init__(self, environ=None):
        env = os.environ if environ is None else environ
        raw = env.get(ENV, "").strip()
        self.depth = int(env.get("G4_TREE_DEPTH", "").strip() or 12)
        # per-budget depths of the dynamic tree ("72:20,40:8"); other budgets and the chain fallback use depth
        self.depths = {int(n): int(d) for n, d in
                       (x.split(":") for x in env.get("G4_TREE_DEPTHS", "").replace(" ", "").split(",") if x)}
        self.max_depth = max([self.depth, *self.depths.values()])
        self.side = int(env.get("G4_TREE_SIDE", "").strip() or 0)
        self.sibs = int(env.get("G4_TREE_SIBS", "").strip() or 1)  # side mode: sibling ranks 2 .. sibs + 1
        self.dyn = env.get("G4_TREE_DYN", "").strip().lower() in ("1", "true", "on", "yes")
        self.beam = int(env.get("G4_TREE_BEAM", "").strip() or 4)
        self.topk = int(env.get("G4_TREE_TOPK", "").strip() or 4)
        # route the draft's multi-row passes (side chains / dynamic tree) through the tree kernel: the B rows of a
        # request read its K/V once instead of B times through unified_attention
        self.draft_attn = env.get("G4_TREE_DRAFT_ATTN", "").strip().lower() in ("1", "true", "on", "yes")
        # context gating (tokens in the request before the step, max over the batch): above max_ctx the step drafts
        # the D-chain and tells the scheduler D drafts (the next verify is vLLM's chain); above mid_ctx (if set) the
        # scheduler is told mid_budget drafts: a prefix of the tree (every mode's node order is topological)
        self.max_ctx = int(env.get("G4_TREE_MAX_CTX", "").strip() or 3072)
        self.mid_ctx = int(env.get("G4_TREE_MID_CTX", "").strip() or 0)
        self.mid_budget = int(env.get("G4_TREE_MID_BUDGET", "").strip() or 0)
        if self.mid_ctx and not (self.depth < self.mid_budget and self.mid_ctx < self.max_ctx):
            raise ValueError("G4_TREE_MID_CTX needs G4_TREE_MID_BUDGET > G4_TREE_DEPTH and G4_TREE_MID_CTX < "
                             "G4_TREE_MAX_CTX")
        self.budgets = tuple(sorted({int(x) for x in raw.split(",") if x.strip()}))
        if not self.budgets:
            raise ValueError(f"{ENV} must list at least one draft-node budget")
        if self.side < 0 or self.side > 7:
            raise ValueError("G4_TREE_SIDE must be 0..7")
        self.k = {}
        if self.depths and not (self.dyn and set(self.depths) <= set(self.budgets) and min(self.depths.values()) >= 2):
            raise ValueError("G4_TREE_DEPTHS needs G4_TREE_DYN, listed budgets and depths >= 2")
        if self.dyn:
            if self.side:
                raise ValueError("G4_TREE_DYN and G4_TREE_SIDE are exclusive")
            if not (1 <= self.beam <= 16 and 1 <= self.topk <= 8):
                raise ValueError("G4_TREE_BEAM must be 1..16 and G4_TREE_TOPK 1..8")
            self.rows_per_req = self.beam
            self.cands = self.cands_of(self.max_depth)
            for n in self.budgets:
                most = self.cands_of(self.depth_of(n))
                if not (1 <= n <= most) or n + 1 > MAX_NODES:
                    raise ValueError(f"{ENV}: dynamic budget {n} must be in [1, {most}] (K + (D - 1) B K) and "
                                     f"N + 1 <= {MAX_NODES}")
                self.k[n] = self.topk
        elif self.side:
            if not 1 <= self.sibs <= 7:
                raise ValueError("G4_TREE_SIBS must be 1..7")
            # chain row + one row per (sibling rank, side-chain slot); padded capture sizes carry the remainder
            self.rows_per_req = 1 + self.sibs * self.side
            full = len(side_template(self.depth, self.side, sibs=self.sibs)[0])
            for n in self.budgets:
                if not (self.depth < n <= full) or n + 1 > MAX_NODES:
                    raise ValueError(f"{ENV}: side-chain budget {n} must be in ({self.depth}, {full}] (D = "
                                     f"{self.depth}, L = {self.side}, sibs = {self.sibs}) and N + 1 <= {MAX_NODES}")
                self.k[n] = self.sibs + 1
        else:
            self.rows_per_req = 1
            for n in self.budgets:
                if n % self.depth or not (2 <= n // self.depth <= 8) or n + 1 > MAX_NODES:
                    raise ValueError(f"{ENV}: budget {n} must be D * k with D = {self.depth}, 2 <= k <= 8, N + 1 "
                                     f"<= {MAX_NODES}")
                self.k[n] = n // self.depth
        # "" = per-shape table (SHAPE_TABLE), else one variant for every shape
        self.variant = {"global": env.get("G4_TREE_ATTN_GLOBAL", "").strip(),
                        "sliding": env.get("G4_TREE_ATTN_SLIDING", "").strip()}
        self.splits = {"global": env.get("G4_TREE_SPLITS_GLOBAL", "").strip() or DEFAULT_SPLITS["global"],
                       "sliding": env.get("G4_TREE_SPLITS_SLIDING", "").strip() or DEFAULT_SPLITS["sliding"]}
        for kind, v in self.splits.items():
            if v not in ("auto", "table") and int(v) < 1:
                raise ValueError(f"G4_TREE_SPLITS_{kind.upper()} must be 'table', 'auto' or >= 1")
        raw_min = env.get("G4_TREE_MIN_SPLIT_TOKENS", "").strip()
        self.min_split_tokens = int(raw_min) if raw_min else None  # None: per-shape table, else 128
        self.log_every = int(env.get("G4_TREE_LOG_EVERY", "").strip() or 200)
        # packed-head split-K kernel (kernels/tree_ctx_attn.py) for the tree verify (G4_TREE_TVA) and the chain
        # verify (G4_TVA_CHAIN) attention of the listed layer kinds
        self.tva = _kinds(env.get("G4_TREE_TVA", ""), "G4_TREE_TVA")
        self.tva_chain = _kinds(env.get("G4_TVA_CHAIN", ""), "G4_TVA_CHAIN")
        self.tva_chain_min_reqs = int(env.get("G4_TVA_CHAIN_MIN_REQS", "").strip() or 4)
        self.tva_chain_max_q = int(env.get("G4_TVA_CHAIN_MAX_Q", "").strip() or 16)
        if self.tva_chain_min_reqs < 1 or not 2 <= self.tva_chain_max_q <= MAX_NODES:
            raise ValueError(f"G4_TVA_CHAIN_MIN_REQS must be >= 1 and G4_TVA_CHAIN_MAX_Q in [2, {MAX_NODES}]")
        self.tva_variant = {k: env.get(f"G4_TVA_VARIANT_{k.upper()}", "").strip() for k in ("global", "sliding")}
        self.tva_splits = {k: int(env.get(f"G4_TVA_SPLITS_{k.upper()}", "").strip() or 0)
                           for k in ("global", "sliding")}
        for k, name in self.tva_variant.items():
            if name and name not in TVA_VARIANTS:
                raise ValueError(f"G4_TVA_VARIANT_{k.upper()}: unknown variant {name!r}; known: {sorted(TVA_VARIANTS)}")
        if any(v < 0 for v in self.tva_splits.values()):
            raise ValueError("G4_TVA_SPLITS_* must be >= 1 (0 / unset = rule)")

    def depth_of(self, n) -> int:
        """Draft passes of node budget n (dynamic tree)."""
        return self.depths.get(int(n), self.depth)

    def cands_of(self, depth: int) -> int:
        return self.topk + (depth - 1) * self.beam * self.topk


def _kinds(raw: str, env_name: str) -> frozenset:
    """Layer kinds from a comma list ("global", "sliding"; "1" / "all" = both; "" = none)."""
    raw = raw.strip().lower()
    if not raw or raw in ("0", "off", "none"):
        return frozenset()
    if raw in ("1", "all", "on", "true", "yes"):
        return frozenset(("global", "sliding"))
    kinds = frozenset(x.strip() for x in raw.split(",") if x.strip())
    if not kinds <= {"global", "sliding"}:
        raise ValueError(f"{env_name}: layer kinds must be 'global' and/or 'sliding', got {raw!r}")
    return kinds


# ------------------------------------------------------------------------------------------------- tree shapes
def leaf_template(depth: int, k: int) -> list[int]:
    """Parents of the milestone-1 tree: root 0, chain 1..D (parent i - 1), then for chain depth d = 1..D the
    rank-2..k siblings of chain node d (parent d - 1), node index D + (d - 1) * (k - 1) + j + 1."""
    parent = [-1] + [i - 1 for i in range(1, depth + 1)]
    for d in range(1, depth + 1):
        parent += [d - 1] * (k - 1)
    return parent


def side_row(d0: int, rho: int, side: int) -> int:
    """Draft row (within a request's rows) holding the side chain of origin depth d0 under the rank-(rho + 1)
    sibling during passes d0 .. d0 + L - 1: 1 + (rho - 1) * L + ((d0 - 1) % L)."""
    return 1 + (rho - 1) * side + (d0 - 1) % side


def side_template(depth: int, side: int, max_draft_nodes: int | None = None, sibs: int = 1):
    """Phase 3a shape: chain 1..D (top-1), then breadth-first by depth the rank-2 .. rank-(sibs + 1) siblings of
    chain node d0 - 1 (depth d0), each with a top-1 side chain (d0, rho, s) at depth d0 + s, s = 1..L, cut at depth
    D and at max_draft_nodes. Returns (parents of the draft nodes 1..N, sources): source of draft node i = (draft
    pass that produces it, row within the request's rows, candidate rank index). Pass 0 is the root row (row 0);
    in pass j >= 1 row 0 is the chain row and side chain (d0, rho) sits in row side_row(d0, rho, L)."""
    parent = [d - 1 for d in range(1, depth + 1)]
    src = [(d - 1, 0, 0) for d in range(1, depth + 1)]
    order = sorted((d0 + s, d0, rho, s) for d0 in range(1, depth + 1) for rho in range(1, sibs + 1)
                   for s in range(side + 1) if d0 + s <= depth)
    index = {}
    for _, d0, rho, s in order:
        if max_draft_nodes is not None and len(parent) >= max_draft_nodes:
            break
        if s == 0:
            parent.append(d0 - 1)
            src.append((d0 - 1, 0, rho))
        else:
            parent.append(index[(d0, rho, s - 1)])
            src.append((d0 + s - 1, side_row(d0, rho, side), 0))
        index[(d0, rho, s)] = len(parent)  # node index (root = 0)
    if max_draft_nodes is not None:
        parent, src = parent[:max_draft_nodes], src[:max_draft_nodes]
    return parent, src


def chain_parents(n: int) -> list[int]:
    return [-1] + list(range(n - 1))


def depth_anc(parent: list[int]):
    """(depth list, ancestor bitmask rows [n][MASK_WORDS] as signed int32) for a topological parent list."""
    n = len(parent)
    depth = [0] * n
    anc = [[0] * MASK_WORDS for _ in range(n)]
    for i in range(n):
        p = parent[i]
        if p >= 0:
            depth[i] = depth[p] + 1
            anc[i] = list(anc[p])
        anc[i][i // 32] |= 1 << (i % 32)
    anc = [[x - (1 << 32) if x >= (1 << 31) else x for x in row] for row in anc]
    return depth, anc


class Shape:
    """Numpy arrays of one tree shape (template or chain), sliced per request to its node count."""

    def __init__(self, parent: list[int]):
        import numpy as np
        depth, anc = depth_anc(parent)
        self.parent = np.asarray(parent, dtype=np.int32)
        self.depth = np.asarray(depth, dtype=np.int32)
        self.anc = np.asarray(anc, dtype=np.int32).reshape(-1, MASK_WORDS)
        self.n = len(parent)


def step_rows(kinds, budgets_of_req, qlens, templates, chain: Shape):
    """Host arrays for the tree requests of one step (rows = sum of qlens, request-major):
    depth, parent, anc [rows, 4], delta = i - depth (position correction)."""
    import numpy as np
    parts_d, parts_p, parts_a, parts_x = [], [], [], []
    for kind, n_b, T in zip(kinds, budgets_of_req, qlens):
        T = int(T)
        sh = templates[int(n_b)] if kind else chain
        if T > sh.n:
            raise RuntimeError(f"{NAME}: request with {T} query rows exceeds its tree shape ({sh.n} nodes)")
        parts_d.append(sh.depth[:T])
        parts_p.append(sh.parent[:T])
        parts_a.append(sh.anc[:T])
        parts_x.append(np.arange(T, dtype=np.int64) - sh.depth[:T])
    return (np.concatenate(parts_d), np.concatenate(parts_p), np.concatenate(parts_a, axis=0),
            np.concatenate(parts_x))


def accept_reference(argmax, tok, cu_l, cu_q, parent_rows, width: int):
    """Torch/python twin of ``_tree_accept`` (CPU tests): per request, walk from the root.
    argmax / tok: per logits row; parent_rows: per token row (rows cu_q[r] + i). Returns (sampled [R, W] int64 (-1
    padded), num_sampled [R] int32, path [R, W] int32 (0 padded), acc [R] int32)."""
    import torch as _t
    R = len(cu_l) - 1
    sampled = _t.full((R, width), -1, dtype=_t.int64)
    path = _t.zeros((R, width), dtype=_t.int32)
    ns = _t.zeros(R, dtype=_t.int32)
    acc = _t.zeros(R, dtype=_t.int32)
    for r in range(R):
        L0, n, q0 = int(cu_l[r]), int(cu_l[r + 1]) - int(cu_l[r]), int(cu_q[r])
        kids = {}
        for i in range(1, n):
            kids.setdefault((int(parent_rows[q0 + i]), int(tok[L0 + i])), i)  # lowest index wins
        cur, a = 0, 0
        for step in range(width):
            t = int(argmax[L0 + cur])
            sampled[r, step] = t
            c = kids.get((cur, t))
            if c is None:
                break
            cur, a = c, a + 1
            if step + 1 < width:
                path[r, step + 1] = cur
        ns[r], acc[r] = a + 1, a
    return sampled, ns, path, acc


# ------------------------------------------------------------------------------------------------------ kernels
# apply.py loads this file as ``g4patch_tree_spec`` during the image build and only needs patch_text: skip the
# torch/triton imports there.
torch = triton = tl = None
TRITON_ERR = "not imported"
if __name__ != "g4patch_" + NAME:
    try:
        import torch
    except Exception:  # noqa: BLE001
        torch = None
    try:
        import triton
        import triton.language as tl
        TRITON_ERR = None
    except Exception as _e:  # noqa: BLE001
        triton = tl = None
        TRITON_ERR = repr(_e)[:300]

if triton is not None:
    # ---- verbatim copy of kernels/tree_verify_attn.py::_tree_attn_partial (tests check the copy) ----
    @triton.jit(do_not_specialize=["num_splits", "min_per"])
    def _tree_attn_partial(
        Q, K, V, BlockTable, SeqLens, CuQ, Depth, Anc,
        Out, PartAcc, PartM, PartL, Counter,
        scale, num_splits, min_per,
        stride_qt, stride_qh,
        stride_kb, stride_ks, stride_kh,
        stride_vb, stride_vs, stride_vh,
        stride_bt, stride_anc,
        stride_ot, stride_oh,
        stride_pa_bh, stride_pa_s, stride_pa_r,
        stride_pm_bh, stride_pm_s,
        KVH: tl.constexpr, G: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_SIZE: tl.constexpr,
        WINDOW: tl.constexpr, DIRECT: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_DV: tl.constexpr,
        NUM_DV_BLOCKS: tl.constexpr, Q_IN_REGS: tl.constexpr, HAS_TREE: tl.constexpr,
    ):
        pid0 = tl.program_id(0)      # (row block, dv block): adjacent programs share K/V tiles through L2
        split = tl.program_id(1)
        bh = tl.program_id(2)
        mb = pid0 // NUM_DV_BLOCKS
        dvb = pid0 % NUM_DV_BLOCKS
        r = bh // KVH
        kvh = bh % KVH

        q_start = tl.load(CuQ + r)
        n_nodes = tl.load(CuQ + r + 1) - q_start
        seq_len = tl.load(SeqLens + r)
        ctx = tl.maximum(seq_len - n_nodes, 0)  # clamp: CUDA-graph capture metadata has seq_lens = 1
        rows = n_nodes * G
        if mb * BLOCK_M >= rows:
            return

        offs_m = mb * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = offs_m < rows
        node = tl.where(row_ok, offs_m // G, 0)
        g = offs_m % G
        tok = (q_start + node).to(tl.int64)
        depth = tl.load(Depth + tok, mask=row_ok, other=0)
        qpos = ctx + depth
        q_rows = Q + tok[:, None] * stride_qt + (kvh * G + g)[:, None] * stride_qh
        offs_dv = dvb * BLOCK_DV + tl.arange(0, BLOCK_DV)
        bt_row = BlockTable + r.to(tl.int64) * stride_bt
        k_head = K + kvh * stride_kh
        v_head = V + kvh * stride_vh

        if Q_IN_REGS:
            offs_dq = tl.arange(0, HEAD_DIM)
            q_all = tl.load(q_rows + offs_dq[None, :], mask=row_ok[:, None], other=0.0)

        # ---- context key range of this program
        hi = ctx
        if WINDOW > 0:
            dmin = tl.min(tl.where(row_ok, depth, 1 << 20), axis=0)
            lo = tl.maximum(ctx + dmin - WINDOW + 1, 0)
        else:
            lo = ctx * 0
        if DIRECT:
            c_start = lo
            c_end = hi
            t_end = n_nodes
        else:
            span = tl.maximum(hi - lo, 0)
            per = tl.maximum((span + num_splits - 1) // num_splits, min_per)  # short contexts: fewer splits
            per = ((per + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
            is_tree = split == num_splits
            c_start = tl.where(is_tree, hi, tl.minimum(lo + split * per, hi))
            c_end = tl.where(is_tree, hi, tl.minimum(c_start + per, hi))
            t_end = tl.where(is_tree, n_nodes, 0)
        if not HAS_TREE:  # context-only rows (draft passes): no tree keys at all
            t_end = t_end * 0

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)

        # ---- committed context (window mask only)
        for n0 in range(c_start, c_end, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            n_ok = offs_n < c_end
            blk = tl.load(bt_row + offs_n // BLOCK_SIZE, mask=n_ok, other=0).to(tl.int64)
            slot = (offs_n % BLOCK_SIZE).to(tl.int64)
            k_off = blk * stride_kb + slot * stride_ks
            v_off = blk * stride_vb + slot * stride_vs
            if Q_IN_REGS:
                kt = tl.load(k_head + k_off[None, :] + offs_dq[:, None], mask=n_ok[None, :], other=0.0)
                s = tl.dot(q_all, kt)
            else:
                s = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
                for d0 in range(0, HEAD_DIM, BLOCK_D):
                    offs_d = d0 + tl.arange(0, BLOCK_D)
                    qc = tl.load(q_rows + offs_d[None, :], mask=row_ok[:, None], other=0.0)
                    kc = tl.load(k_head + k_off[None, :] + offs_d[:, None], mask=n_ok[None, :], other=0.0)
                    s += tl.dot(qc, kc)
            s = s * scale
            valid = row_ok[:, None] & n_ok[None, :]
            if WINDOW > 0:
                valid = valid & ((qpos[:, None] - offs_n[None, :]) < WINDOW)
            s = tl.where(valid, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2((m_i - m_safe) * 1.4426950408889634)
            p = tl.exp2((s - m_safe[:, None]) * 1.4426950408889634)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            vt = tl.load(v_head + v_off[:, None] + offs_dv[None, :], mask=n_ok[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(vt.dtype), vt)
            m_i = m_new

        # ---- tree nodes (ancestor bitmask); keys ctx + k, k in [0, n_nodes)
        for k0 in range(0, t_end, BLOCK_N):
            offs_k = k0 + tl.arange(0, BLOCK_N)
            j = ctx + offs_k
            k_ok = (offs_k < t_end) & (j < seq_len)
            blk = tl.load(bt_row + j // BLOCK_SIZE, mask=k_ok, other=0).to(tl.int64)
            slot = (j % BLOCK_SIZE).to(tl.int64)
            k_off = blk * stride_kb + slot * stride_ks
            v_off = blk * stride_vb + slot * stride_vs
            if Q_IN_REGS:
                kt = tl.load(k_head + k_off[None, :] + offs_dq[:, None], mask=k_ok[None, :], other=0.0)
                s = tl.dot(q_all, kt)
            else:
                s = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
                for d0 in range(0, HEAD_DIM, BLOCK_D):
                    offs_d = d0 + tl.arange(0, BLOCK_D)
                    qc = tl.load(q_rows + offs_d[None, :], mask=row_ok[:, None], other=0.0)
                    kc = tl.load(k_head + k_off[None, :] + offs_d[:, None], mask=k_ok[None, :], other=0.0)
                    s += tl.dot(qc, kc)
            s = s * scale
            both = row_ok[:, None] & k_ok[None, :]
            word = tl.load(Anc + tok[:, None] * stride_anc + (offs_k // 32)[None, :], mask=both, other=0)
            bit = (word >> (offs_k % 32)[None, :]) & 1
            s = tl.where(both & (bit != 0), s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2((m_i - m_safe) * 1.4426950408889634)
            p = tl.exp2((s - m_safe[:, None]) * 1.4426950408889634)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            vt = tl.load(v_head + v_off[:, None] + offs_dv[None, :], mask=k_ok[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(vt.dtype), vt)
            m_i = m_new

        if DIRECT:
            o = acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]
            o_ptr = Out + tok[:, None] * stride_ot + (kvh * G + g)[:, None] * stride_oh + offs_dv[None, :]
            tl.store(o_ptr, o.to(Out.dtype.element_ty), mask=row_ok[:, None])
        else:
            pa = PartAcc + bh.to(tl.int64) * stride_pa_bh
            pa_rows = offs_m[:, None] * stride_pa_r + offs_dv[None, :]
            # rows of an empty split (l == 0) skip the acc store; the merge skips their acc load
            tl.store(pa + split * stride_pa_s + pa_rows, acc, mask=(row_ok & (l_i > 0.0))[:, None])
            pm = PartM + bh.to(tl.int64) * stride_pm_bh + offs_m
            pl = PartL + bh.to(tl.int64) * stride_pm_bh + offs_m
            tl.store(pm + split * stride_pm_s, m_i, mask=row_ok)  # every dv block stores the same m / l
            tl.store(pl + split * stride_pm_s, l_i, mask=row_ok)
            # The last split of this (request, KV head, row block, dv block) to arrive merges all partials (no
            # merge launch). acq_rel: the other splits store their partials before their increment, which
            # happens-before this program's loads. The merger resets the counter (CUDA-graph replay safe).
            n_parts = num_splits + 1
            cidx = bh * tl.num_programs(0) + pid0
            prev = tl.atomic_add(Counter + cidx, 1, sem="acq_rel")
            if prev == n_parts - 1:
                m_max = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
                for sp in range(0, n_parts):
                    m_max = tl.maximum(m_max, tl.load(pm + sp * stride_pm_s, mask=row_ok, other=float("-inf")))
                m_ref = tl.where(m_max == float("-inf"), 0.0, m_max)
                l_tot = tl.zeros([BLOCK_M], dtype=tl.float32)
                o = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
                for sp in range(0, n_parts):
                    m_s = tl.load(pm + sp * stride_pm_s, mask=row_ok, other=float("-inf"))
                    l_s = tl.load(pl + sp * stride_pm_s, mask=row_ok, other=0.0)
                    w = tl.exp2((m_s - m_ref) * 1.4426950408889634)
                    l_tot += l_s * w
                    o += tl.load(pa + sp * stride_pa_s + pa_rows, mask=(row_ok & (l_s > 0.0))[:, None],
                                 other=0.0) * w[:, None]
                o = o / tl.where(l_tot > 0.0, l_tot, 1.0)[:, None]
                o_ptr = Out + tok[:, None] * stride_ot + (kvh * G + g)[:, None] * stride_oh + offs_dv[None, :]
                tl.store(o_ptr, o.to(Out.dtype.element_ty), mask=row_ok[:, None])
                tl.atomic_xchg(Counter + cidx, 0)

    # ---- verbatim copy of kernels/tree_kv_compact.py::_tree_kv_compact ----
    @triton.jit
    def _tree_kv_compact(
        LayerPtrs, LayerGroup, BtPtrs, BtStrides, Ctx, Path, AccLen,
        stride_path, stride_block, stride_slot, stride_head,
        BLOCK_SIZE: tl.constexpr, KVH: tl.constexpr, ROW: tl.constexpr, ELEM_BYTES: tl.constexpr,
        MAX_PATH: tl.constexpr, CHUNK: tl.constexpr,
    ):
        r = tl.program_id(0)
        lay = tl.program_id(1)
        c = tl.program_id(2)
        a = tl.load(AccLen + r)
        if a <= 0:
            return
        ctx = tl.load(Ctx + r).to(tl.int64)
        raw = tl.load(LayerPtrs + lay)
        if ELEM_BYTES == 1:
            base = tl.cast(raw, tl.pointer_type(tl.int8))
        elif ELEM_BYTES == 2:
            base = tl.cast(raw, tl.pointer_type(tl.int16))
        else:
            base = tl.cast(raw, tl.pointer_type(tl.int32))
        base = tl.multiple_of(base, 16)
        grp = tl.load(LayerGroup + lay)
        bt = tl.cast(tl.load(BtPtrs + grp), tl.pointer_type(tl.int32)) + r.to(tl.int64) * tl.load(BtStrides + grp)
        offs = c * CHUNK + tl.arange(0, CHUNK)
        ok = offs < KVH * ROW
        eoff = (offs // ROW).to(tl.int64) * stride_head + (offs % ROW)
        for k in range(1, MAX_PATH):
            p = tl.load(Path + r.to(tl.int64) * stride_path + k)
            move = (k <= a) & (p != k)
            # branch-free: a non-move points both addresses at the root token (always allocated) and masks off
            src = ctx + tl.where(move, p, 0)
            dst = ctx + tl.where(move, k, 0)
            sb = tl.load(bt + src // BLOCK_SIZE).to(tl.int64)
            db = tl.load(bt + dst // BLOCK_SIZE).to(tl.int64)
            m = ok & move
            x = tl.load(base + sb * stride_block + (src % BLOCK_SIZE) * stride_slot + eoff, mask=m)
            tl.debug_barrier()  # every thread has read move k's source before any thread writes its destination
            tl.store(base + db * stride_block + (dst % BLOCK_SIZE) * stride_slot + eoff, x, mask=m)
            tl.debug_barrier()  # ... and move k's destination is written before move k+1 reads

    @triton.jit
    def _tree_accept(Argmax, Tok, CuL, CuQ, Parent, Sampled, NumSampled, Path, Acc,
                     stride_s, stride_p, W: tl.constexpr, NPAD: tl.constexpr):
        # One program per request: greedy walk from the root (node 0) along the child whose token equals the
        # target's argmax at the current node; lowest node index wins (siblings are distinct by construction).
        r = tl.program_id(0)
        L0 = tl.load(CuL + r)
        n = tl.load(CuL + r + 1) - L0
        q0 = tl.load(CuQ + r)
        offs = tl.arange(0, NPAD)
        valid = (offs >= 1) & (offs < n)
        par = tl.load(Parent + q0 + offs, mask=valid, other=-2)
        tk = tl.load(Tok + L0 + offs, mask=valid, other=-1).to(tl.int64)
        cur = n * 0
        a = n * 0
        active = n > 0
        tl.store(Path + r * stride_p, cur)
        for step in range(0, W):
            t = tl.load(Argmax + L0 + cur, mask=active, other=0).to(tl.int64)
            tl.store(Sampled + r * stride_s + step, t, mask=active)
            match = valid & (par == cur) & (tk == t) & active
            nxt = tl.min(tl.where(match, offs, NPAD), axis=0)
            active = active & (nxt < NPAD)
            cur = tl.where(active, nxt, cur)
            a = a + active.to(tl.int32)
            tl.store(Path + r * stride_p + step + 1, cur, mask=active & (step + 1 < W))
        tl.store(NumSampled + r, a + 1)
        tl.store(Acc + r, a)


# Gluon (Triton >= 3.5) for the packed-head split-K tree verify attention (G4_TREE_TVA / G4_TVA_CHAIN)
gluon = gl = cp = mma_v2 = None
GLUON_ERROR = "not imported"
if triton is not None:
    try:
        from triton.experimental import gluon
        from triton.experimental.gluon import language as gl
        from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
        from triton.experimental.gluon.language.nvidia.ampere import mma_v2
        GLUON_ERROR = None
    except Exception as _e:  # noqa: BLE001
        gluon = gl = cp = mma_v2 = None
        GLUON_ERROR = repr(_e)[:300]

# --- tva kernel begin (identical in kernels/tree_ctx_attn.py and src/g4bench/patches/tree_spec.py) ---
if gluon is not None:
    @gluon.jit
    def _g4_tva_rows(bt_row, n0, n_hi, stride_kb, stride_ks,
                     ROWS: gl.constexpr, BLOCK_SIZE: gl.constexpr, lay: gl.constexpr):
        """int64 offsets (relative to the KV head base) of paged KV rows [n0, n0 + ROWS) and validity (< n_hi)."""
        offs_n = n0 + gl.arange(0, ROWS, layout=lay)
        ok = offs_n < n_hi
        page = gl.load(bt_row + offs_n // BLOCK_SIZE, mask=ok, other=0).to(gl.int64)
        row = page * stride_kb + (offs_n % BLOCK_SIZE).to(gl.int64) * stride_ks
        return row, ok

    @gluon.jit
    def _g4_tva_tile(t, n_ct, c_start, c_end, ctx, tree_hi, BLOCK_N: gl.constexpr):
        """(first key, key end) of tile t of a program's sequence: context tiles, then tree tiles."""
        is_tr = (t >= n_ct).to(gl.int32)
        n0 = (1 - is_tr) * (c_start + t * BLOCK_N) + is_tr * (ctx + (t - n_ct) * BLOCK_N)
        hi = (1 - is_tr) * c_end + is_tr * tree_hi
        return n0, hi

    @gluon.jit
    def _g4_tva_issue(dst, k_base, v_base, rows, ok, C2: gl.constexpr, NC: gl.constexpr, CD: gl.constexpr,
                      blk: gl.constexpr):
        offs_d = gl.arange(0, CD, layout=gl.SliceLayout(0, blk))
        msk = gl.expand_dims(ok, 1) & gl.expand_dims(offs_d < CD, 0)
        if C2 < NC:
            ptrs = k_base + gl.expand_dims(rows, 1) + gl.expand_dims(C2 * CD + offs_d, 0)
        else:
            ptrs = v_base + gl.expand_dims(rows, 1) + gl.expand_dims((C2 - NC) * CD + offs_d, 0)
        cp.async_load(dst, ptrs, mask=msk)
        cp.commit_group()

    @gluon.jit
    def _g4_tva_step_issue(ring, g0, k_base, v_base, r_cur, ok_cur, r_nxt, ok_nxt, C2: gl.constexpr,
                           NC: gl.constexpr, CD: gl.constexpr, STAGES: gl.constexpr, STATIC_SLOTS: gl.constexpr,
                           blk: gl.constexpr):
        if STATIC_SLOTS:
            dst = ring.index(C2 % STAGES)
        else:
            dst = ring.index((g0 + C2) % STAGES)
        if C2 < 2 * NC:
            _g4_tva_issue(dst, k_base, v_base, r_cur, ok_cur, C2, NC, CD, blk)
        else:
            _g4_tva_issue(dst, k_base, v_base, r_nxt, ok_nxt, C2 - 2 * NC, NC, CD, blk)

    @gluon.jit
    def _g4_tva_pick(c: gl.constexpr, a0, a1, a2, a3, a4, a5, a6, a7):
        if c == 0:
            o = a0
        if c == 1:
            o = a1
        if c == 2:
            o = a2
        if c == 3:
            o = a3
        if c == 4:
            o = a4
        if c == 5:
            o = a5
        if c == 6:
            o = a6
        if c == 7:
            o = a7
        return o

    @gluon.jit
    def _g4_tva_fwd(
        Q, KC, VC, Out, BT, SEQ, CU, Depth, Anc, PartAcc, PartM, PartL, Counter,
        qk_scale, num_splits, min_per,
        stride_qt, stride_qh, stride_kb, stride_ks, stride_kh, stride_ot, stride_oh, stride_bt, stride_anc,
        stride_pa_bh, stride_pa_s, stride_pa_r, stride_pm_bh, stride_pm_s,
        KVH: gl.constexpr, G: gl.constexpr, HEAD_DIM: gl.constexpr, WINDOW: gl.constexpr,
        BLOCK_SIZE: gl.constexpr, MASK: gl.constexpr, HAS_TREE: gl.constexpr, DIRECT: gl.constexpr,
        BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, CD: gl.constexpr, NC: gl.constexpr,
        STAGES: gl.constexpr, STATIC_SLOTS: gl.constexpr, WM: gl.constexpr, WN: gl.constexpr, NW: gl.constexpr,
        TPR: gl.constexpr, TPC: gl.constexpr, KW_QK: gl.constexpr, KW_PV: gl.constexpr,
        P_PP: gl.constexpr, P_MP: gl.constexpr,
    ):
        """Packed-head split-K tree verify attention (see kernels/tree_ctx_attn.py). Program = (row block, split,
        request * KVH + KV head). MASK 1: ancestor bitmask (Depth, Anc); MASK 0: causal chain (depth = node)."""
        L: gl.constexpr = STAGES - 1
        mma: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[WM, WN], instr_shape=[16, 8])
        dot_a_qk: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=KW_QK)
        dot_b_qk: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=KW_QK)
        dot_a_pv: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=KW_PV)
        dot_b_pv: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=KW_PV)
        blk: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 8], threads_per_warp=[TPR, TPC],
                                             warps_per_cta=[NW, 1], order=[1, 0])
        smem_l: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=8, order=[1, 0])
        row_l: gl.constexpr = gl.SliceLayout(1, mma)
        col_l: gl.constexpr = gl.SliceLayout(0, mma)
        nrow_l: gl.constexpr = gl.SliceLayout(1, blk)

        mb = gl.program_id(0)
        split = gl.program_id(1)
        bh = gl.program_id(2)
        r = bh // KVH
        kvh = bh % KVH
        q0 = gl.load(CU + r)
        T = gl.load(CU + r + 1) - q0
        seq_len = gl.load(SEQ + r)
        ctx = gl.maximum(seq_len - T, 0)        # clamp: CUDA-graph capture metadata
        rows = T * G
        if mb * BLOCK_M >= rows:
            return
        # ---- per-row metadata (padded rows duplicate the block's last valid row; never stored)
        offs_m = mb * BLOCK_M + gl.arange(0, BLOCK_M, layout=row_l)
        row_ok = offs_m < rows
        node = gl.minimum(offs_m // G, T - 1)
        if MASK == 1:
            depth = gl.load(Depth + q0 + node)
        else:
            depth = node
        qpos = ctx + depth
        # ---- this program's key ranges
        if WINDOW > 0:
            dmin = gl.min(depth, axis=0)
            dmax = gl.max(depth, axis=0)
            lo = gl.maximum(ctx + dmin - WINDOW + 1, 0)
        else:
            dmax = gl.max(depth, axis=0)
            lo = ctx * 0
        span = gl.maximum(ctx - lo, 0)
        # the tree tiles ride on the last split: count them in the balance so it gets fewer context tiles
        tree_tok = ((T + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        if not HAS_TREE:
            tree_tok = tree_tok * 0
        per = gl.maximum((span + tree_tok + num_splits - 1) // num_splits, min_per)
        per = ((per + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        c_start = gl.minimum(lo + split * per, ctx)
        c_end = gl.minimum(c_start + per, ctx)
        n_ct = (c_end - c_start + BLOCK_N - 1) // BLOCK_N
        t_end = T * (split == num_splits - 1).to(gl.int32)
        if not HAS_TREE:
            t_end = t_end * 0
        tree_hi = ctx + t_end
        n_tiles = n_ct + (t_end + BLOCK_N - 1) // BLOCK_N

        q_smem = gl.allocate_shared_memory(Q.dtype.element_ty, [BLOCK_M, HEAD_DIM], smem_l)
        ring = gl.allocate_shared_memory(KC.dtype.element_ty, [STAGES, BLOCK_N, CD], smem_l)
        offs_qr = mb * BLOCK_M + gl.arange(0, BLOCK_M, layout=nrow_l)
        q_row = (q0 + offs_qr // G) * stride_qt + (kvh * G + offs_qr % G) * stride_qh
        offs_qd = gl.arange(0, CD, layout=gl.SliceLayout(0, blk))
        q_msk = gl.expand_dims(offs_qr < rows, 1) & gl.expand_dims(offs_qd < CD, 0)
        for i in gl.static_range(NC):
            cp.async_load(q_smem.slice(i * CD, CD, dim=1),
                          Q + gl.expand_dims(q_row, 1) + gl.expand_dims(i * CD + offs_qd, 0), mask=q_msk)
        cp.commit_group()

        bt_row = BT + r.to(gl.int64) * stride_bt
        k_base = KC + kvh * stride_kh
        v_base = VC + kvh * stride_kh
        n0c, hic = _g4_tva_tile(n_ct * 0, n_ct, c_start, c_end, ctx, tree_hi, BLOCK_N)
        r_cur, ok_cur = _g4_tva_rows(bt_row, n0c, hic, stride_kb, stride_ks, BLOCK_N, BLOCK_SIZE, nrow_l)
        for c in gl.static_range(L):
            _g4_tva_issue(ring.index(c), k_base, v_base, r_cur, ok_cur, c, NC, CD, blk)

        m_i = gl.full([BLOCK_M], float("-inf"), gl.float32, row_l)
        l_i = gl.zeros([BLOCK_M], gl.float32, row_l)
        acc0 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc1 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc2 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc3 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc4 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc5 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc6 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc7 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        if WN > 1:
            p_l: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=P_PP, max_phase=P_MP, order=[1, 0])
            p_smem = gl.allocate_shared_memory(VC.dtype.element_ty, [BLOCK_M, BLOCK_N], p_l)

        for t in range(0, n_tiles):
            g0 = t * (2 * NC)
            n0, hi = _g4_tva_tile(t, n_ct, c_start, c_end, ctx, tree_hi, BLOCK_N)
            n0n, hin = _g4_tva_tile(t + 1, n_ct, c_start, c_end, ctx, tree_hi, BLOCK_N)
            r_nxt, ok_nxt = _g4_tva_rows(bt_row, n0n, hin, stride_kb, stride_ks, BLOCK_N, BLOCK_SIZE, nrow_l)
            s = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mma)
            for c in gl.static_range(NC):
                cp.wait_group(L - 1)
                gl.barrier()
                _g4_tva_step_issue(ring, g0, k_base, v_base, r_cur, ok_cur, r_nxt, ok_nxt, c + L, NC, CD,
                                   STAGES, STATIC_SLOTS, blk)
                qa = q_smem.slice(c * CD, CD, dim=1).load(dot_a_qk)
                if STATIC_SLOTS:
                    k_sl = ring.index(c % STAGES)
                else:
                    k_sl = ring.index((g0 + c) % STAGES)
                kb = k_sl.permute((1, 0)).load(dot_b_qk)
                s = mma_v2(qa, kb, s)

            # ---- masks: tree tiles always; context tiles at the split tail / window edge only
            offs_n = n0 + gl.arange(0, BLOCK_N, layout=col_l)
            if t >= n_ct:
                kk = offs_n - ctx
                if MASK == 1:
                    word = gl.load(Anc + gl.expand_dims((q0 + node) * stride_anc, 1)
                                   + gl.expand_dims(kk // 32, 0),
                                   mask=gl.expand_dims(offs_n < hi, 0) & gl.expand_dims(row_ok, 1), other=0)
                    vis = ((word >> gl.expand_dims(kk % 32, 0)) & 1) != 0
                else:
                    vis = gl.expand_dims(kk, 0) <= gl.expand_dims(node, 1)
                vis = vis & gl.expand_dims(offs_n < hi, 0)
                s = gl.where(vis, s, float("-inf"))
            else:
                need = n0 + BLOCK_N > hi
                if WINDOW > 0:
                    need = need | (ctx + dmax - n0 >= WINDOW)
                if need:
                    vis = gl.expand_dims(offs_n < hi, 0)
                    if WINDOW > 0:
                        vis = vis & ((gl.expand_dims(qpos, 1) - gl.expand_dims(offs_n, 0)) < WINDOW)
                    s = gl.where(vis, s, float("-inf"))
            m_new = gl.maximum(m_i, gl.max(s, axis=1) * qk_scale)
            m_use = gl.where(m_new == float("-inf"), 0.0, m_new)
            alpha_r = gl.exp2(m_i - m_use)
            alpha = gl.expand_dims(alpha_r, 1)
            p = gl.exp2(s * qk_scale - gl.expand_dims(m_use, 1))
            l_i = l_i * alpha_r + gl.sum(p, axis=1)
            m_i = m_new
            acc0 = acc0 * alpha
            acc1 = acc1 * alpha
            if NC > 2:
                acc2 = acc2 * alpha
                acc3 = acc3 * alpha
            if NC > 4:
                acc4 = acc4 * alpha
                acc5 = acc5 * alpha
                acc6 = acc6 * alpha
                acc7 = acc7 * alpha
            if WN > 1:
                p_smem.store(p.to(VC.dtype.element_ty))
                gl.barrier()
                pa = p_smem.load(dot_a_pv)
            else:
                pa = gl.convert_layout(p.to(VC.dtype.element_ty), dot_a_pv)
            for c in gl.static_range(NC):
                cp.wait_group(L - 1)
                gl.barrier()
                _g4_tva_step_issue(ring, g0, k_base, v_base, r_cur, ok_cur, r_nxt, ok_nxt, NC + c + L, NC, CD,
                                   STAGES, STATIC_SLOTS, blk)
                if STATIC_SLOTS:
                    v_sl = ring.index((NC + c) % STAGES)
                else:
                    v_sl = ring.index((g0 + NC + c) % STAGES)
                vb = v_sl.load(dot_b_pv)
                if c == 0:
                    acc0 = mma_v2(pa, vb, acc0)
                if c == 1:
                    acc1 = mma_v2(pa, vb, acc1)
                if c == 2:
                    acc2 = mma_v2(pa, vb, acc2)
                if c == 3:
                    acc3 = mma_v2(pa, vb, acc3)
                if c == 4:
                    acc4 = mma_v2(pa, vb, acc4)
                if c == 5:
                    acc5 = mma_v2(pa, vb, acc5)
                if c == 6:
                    acc6 = mma_v2(pa, vb, acc6)
                if c == 7:
                    acc7 = mma_v2(pa, vb, acc7)
            r_cur = r_nxt
            ok_cur = ok_nxt
        cp.wait_group(0)

        head = kvh * G + offs_m % G
        o_rows = Out + gl.expand_dims((q0 + node) * stride_ot + head * stride_oh, 1)
        rmask = gl.expand_dims(row_ok, 1)
        if DIRECT:
            inv = gl.expand_dims(1.0 / gl.where(l_i > 0.0, l_i, 1.0), 1)
            for c in gl.static_range(NC):
                offs_d = c * CD + gl.arange(0, CD, layout=col_l)
                o = _g4_tva_pick(c, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7)
                gl.store(o_rows + gl.expand_dims(offs_d, 0), (o * inv).to(Out.dtype.element_ty),
                         mask=rmask & gl.expand_dims(offs_d < HEAD_DIM, 0))
        else:
            pa_base = PartAcc + bh.to(gl.int64) * stride_pa_bh
            pa_rows = gl.expand_dims(offs_m.to(gl.int64) * stride_pa_r, 1)
            pm = PartM + bh.to(gl.int64) * stride_pm_bh + offs_m
            pl = PartL + bh.to(gl.int64) * stride_pm_bh + offs_m
            live = rmask & gl.expand_dims(l_i > 0.0, 1)   # empty rows skip the acc store (merge skips the load)
            for c in gl.static_range(NC):
                offs_d = c * CD + gl.arange(0, CD, layout=col_l)
                o = _g4_tva_pick(c, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7)
                gl.store(pa_base + split * stride_pa_s + pa_rows + gl.expand_dims(offs_d, 0), o,
                         mask=live & gl.expand_dims(offs_d < HEAD_DIM, 0))
            gl.store(pm + split * stride_pm_s, m_i, mask=row_ok)
            gl.store(pl + split * stride_pm_s, l_i, mask=row_ok)
            # last-arriving split merges (barrier: every warp's partial stores precede the release)
            gl.barrier()
            cidx = bh * gl.num_programs(0) + mb
            prev = gl.atomic_add(Counter + cidx, 1, sem="acq_rel")
            gl.barrier()
            if prev == num_splits - 1:
                m_max = gl.full([BLOCK_M], float("-inf"), gl.float32, row_l)
                for sp in range(0, num_splits):
                    m_max = gl.maximum(m_max, gl.load(pm + sp * stride_pm_s, mask=row_ok, other=float("-inf")))
                m_ref = gl.where(m_max == float("-inf"), 0.0, m_max)
                l_tot = gl.zeros([BLOCK_M], gl.float32, row_l)
                for sp in range(0, num_splits):
                    m_s = gl.load(pm + sp * stride_pm_s, mask=row_ok, other=float("-inf"))
                    l_tot += gl.load(pl + sp * stride_pm_s, mask=row_ok, other=0.0) * gl.exp2(m_s - m_ref)
                inv = gl.expand_dims(1.0 / gl.where(l_tot > 0.0, l_tot, 1.0), 1)
                for c in gl.static_range(NC):
                    offs_d = c * CD + gl.arange(0, CD, layout=col_l)
                    o = gl.zeros([BLOCK_M, CD], gl.float32, mma)
                    for sp in range(0, num_splits):
                        m_s = gl.load(pm + sp * stride_pm_s, mask=row_ok, other=float("-inf"))
                        l_s = gl.load(pl + sp * stride_pm_s, mask=row_ok, other=0.0)
                        w = gl.expand_dims(gl.exp2(m_s - m_ref), 1)
                        o += gl.load(pa_base + sp * stride_pa_s + pa_rows + gl.expand_dims(offs_d, 0),
                                     mask=rmask & gl.expand_dims(l_s > 0.0, 1), other=0.0) * w
                    gl.store(o_rows + gl.expand_dims(offs_d, 0), (o * inv).to(Out.dtype.element_ty),
                             mask=rmask & gl.expand_dims(offs_d < HEAD_DIM, 0))
                gl.atomic_xchg(Counter + cidx, 0)
# --- tva kernel end ---


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


VARIANTS = {  # name -> (block_m, block_n, block_d, block_dv, warps, stages); = kernels/tree_verify_attn.py tables
    "g_m32_n32_d512": (32, 32, 512, 512, 8, 1),
    "g_m16_n32_d512": (16, 32, 512, 512, 4, 1),
    "g_m64_n32_dv256": (64, 32, 64, 256, 8, 2),
    "g_m64_n16_dv512": (64, 16, 64, 512, 8, 1),
    "s_m32_n32_d256": (32, 32, 256, 256, 4, 2),
    "s_m64_n32_d256": (64, 32, 256, 256, 8, 2),
    "s_m16_n32_d256": (16, 32, 256, 256, 4, 2),
    "s_m64_n64_d256": (64, 64, 64, 256, 8, 2),
    "g_m64_n32_d512_dv256": (64, 32, 512, 256, 8, 1),
    "g_m32_n32_d512_dv256": (32, 32, 512, 256, 4, 1),
    "g_m128_n16_d512_dv128": (128, 16, 512, 128, 8, 1),
    "s_m64_n32_d256_dv128": (64, 32, 256, 128, 4, 2),
    "s_m128_n32_d256_dv128": (128, 32, 256, 128, 8, 2),
    "s_m128_n16_d256_dv64": (128, 16, 256, 64, 8, 2),
}
MAX_SPLITS = 16
# Default context splits per layer type (G4_TREE_SPLITS_*). Milestone-1 profile (D-113): the old auto rule (programs
# >= 2 x SMs, up to 16 splits) plus a separate merge kernel cost 31 + 15 us per layer at 49 nodes; the Phase 1 bench
# (results/kernels/*tree_verify_attn_bench*) has sliding best at 4 splits and global improving up to ~8.
DEFAULT_SPLITS = {"global": "table", "sliding": "table"}
# Per-shape defaults (variant, splits, min split tokens) from the split sweeps
# results/kernels/20261119T235033Z-tree_verify_attn_bench-bddd4d (min split tokens 128) and
# results/kernels/20261120T000013Z-tree_verify_attn_bench-11f5c0 (64; adds the Q-in-registers dv-split variants,
# none of which won): the entry minimising cold us at 1K + 8K context (splits are baked into the CUDA graphs per
# (requests, nodes), so one choice serves every context; the device-side min split tokens adapts it). Key:
# (layer type, requests) -> [(max nodes, variant, splits, min split tokens)], first bucket with nodes <= max wins;
# beyond the last bucket / more requests: the G4_TREE_ATTN_* variant (or the m32 default) and the auto rule.
SHAPE_TABLE = {
    ("global", 1): [(25, "g_m32_n32_d512", 8, 64), (45, "g_m16_n32_d512", 8, 128), (72, "g_m16_n32_d512", 16, 64)],
    ("global", 2): [(25, "g_m16_n32_d512", 16, 64), (45, "g_m32_n32_d512", 4, 128),
                    (72, "g_m32_n32_d512", 16, 128)],
    ("sliding", 1): [(25, "s_m16_n32_d256", 4, 64), (45, "s_m16_n32_d256", 4, 128), (72, "s_m16_n32_d256", 4, 64)],
    ("sliding", 2): [(25, "s_m16_n32_d256", 4, 64), (72, "s_m64_n32_d256", 4, 64)],
}


GEMMA4_SHAPES = {"global": (1, 512, 16), "sliding": (8, 256, 16)}  # (KV heads, head_dim, q heads) fallback


def layer_shapes(forward_context) -> tuple[dict, int]:
    """{"global"|"sliding": (num_kv_heads, head_dim, num_q_heads)} from the target's attention layers (their impls),
    skipping KV-shared (draft) layers; layer types missing from the context fall back to Gemma 4's shapes."""
    found: dict = {}
    for layer in (forward_context or {}).values():
        impl = getattr(layer, "impl", None)
        if impl is None or getattr(layer, "kv_sharing_target_layer_name", None):
            continue
        try:
            kvh, hd, hq = int(impl.num_kv_heads), int(impl.head_size), int(impl.num_heads)
        except (AttributeError, TypeError, ValueError):
            continue
        sw = getattr(impl, "sliding_window", None)
        kind = "sliding" if sw is not None and sw[0] is not None and sw[0] >= 0 else "global"
        prev = found.setdefault(kind, (kvh, hd, hq))
        if prev != (kvh, hd, hq):
            raise RuntimeError(f"{NAME}: {kind} attention layers with different shapes: {prev} vs {(kvh, hd, hq)}")
    shapes = {k: found.get(k, v) for k, v in GEMMA4_SHAPES.items()}
    return shapes, shapes["global"][2]


def rows_padded(max_nodes: int, group: int, block_m: int) -> int:
    return _cdiv(max_nodes * group, block_m) * block_m


def auto_splits(num_reqs: int, kvh: int, max_nodes: int, group: int, head_dim: int, var: tuple, sms: int) -> int:
    """Context splits baked per (requests, nodes) for G4_TREE_SPLITS_* = auto: enough programs for ~1 x SMs, power
    of two, <= MAX_SPLITS; the kernel's device-side min_per turns unneeded splits into empty ones on short
    contexts."""
    bm, _, _, bdv = var[:4]
    progs = num_reqs * kvh * _cdiv(max_nodes * group, bm) * (head_dim // bdv)
    want = max(1, _cdiv(sms, max(progs, 1)))
    s = 1
    while s < want and s < MAX_SPLITS:
        s *= 2
    return s


def tree_verify_attention(q, key_cache, value_cache, block_table, seq_lens, cu_q, depth, anc, out, scale, window,
                          max_nodes, num_splits, var, ws, min_split_tokens, has_tree=True):
    """Launcher (same contract as kernels/tree_verify_attn.tree_verify_attention; var = VARIANTS tuple; ws =
    (part_acc, part_m, part_l, counters) for SPLIT mode). One launch: SPLIT merges in the last-arriving split."""
    bm, bn, bd, bdv, warps, stages = var
    rows_total, num_heads, head_dim = q.shape
    num_reqs = block_table.shape[0]
    block_size, num_kv_heads = key_cache.shape[1], key_cache.shape[2]
    group = num_heads // num_kv_heads
    n_dv = head_dim // bdv
    n_mb = _cdiv(max_nodes * group, bm)
    direct = num_splits <= 1
    if direct:
        pa = pm = pl = cnt = out
        spa, spm = (0, 0, 0), (0, 0)
    else:
        pa, pm, pl, cnt = ws
        spa = (pa.stride(0), pa.stride(1), pa.stride(2))
        spm = (pm.stride(0), pm.stride(1))
    grid = (n_mb * n_dv, 1 if direct else num_splits + 1, num_reqs * num_kv_heads)
    _tree_attn_partial[grid](
        q, key_cache, value_cache, block_table, seq_lens, cu_q, depth, anc,
        out, pa, pm, pl, cnt,
        float(scale), int(num_splits), int(min_split_tokens),
        q.stride(0), q.stride(1),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
        block_table.stride(0), anc.stride(0),
        out.stride(0), out.stride(1),
        spa[0], spa[1], spa[2],
        spm[0], spm[1],
        KVH=num_kv_heads, G=group, HEAD_DIM=head_dim, BLOCK_SIZE=block_size,
        WINDOW=int(window), DIRECT=direct,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_D=bd, BLOCK_DV=bdv,
        NUM_DV_BLOCKS=n_dv, Q_IN_REGS=bd == head_dim, HAS_TREE=bool(has_tree),
        num_warps=warps, num_stages=stages,
    )
    return out


# ---- packed-head split-K tree verify attention ("tva", kernels/tree_ctx_attn.py; G4_TREE_TVA / G4_TVA_CHAIN)
TVA_VARIANTS = {  # name -> (block_m, block_n, chunk, wm, wn, stages); = kernels/tree_ctx_attn.py tables
    "t_m64_n64_c64_w4x2_s3": (64, 64, 64, 4, 2, 3),
    "t_m64_n64_c64_w4x2_s2": (64, 64, 64, 4, 2, 2),
    "t_m64_n32_c64_w4x2_s4": (64, 32, 64, 4, 2, 4),
    "t_m64_n32_c64_w4x2_s6": (64, 32, 64, 4, 2, 6),
    "t_m32_n64_c64_w2x2_s6": (32, 64, 64, 2, 2, 6),
    "t_m32_n64_c64_w2x2_s4": (32, 64, 64, 2, 2, 4),
    "t_m32_n32_c64_w2x2_s4": (32, 32, 64, 2, 2, 4),
    "t_m16_n64_c64_w1x4_s4": (16, 64, 64, 1, 4, 4),
    "t_m64_n64_c64_w4x1_s4": (64, 64, 64, 4, 1, 4),
    "t_m64_n32_c64_w4x1_s4": (64, 32, 64, 4, 1, 4),
    "t_m32_n32_c64_w2x1_s4": (32, 32, 64, 2, 1, 4),
    "t_m32_n64_c64_w2x2_s4": (32, 64, 64, 2, 2, 4),
    "t_m16_n64_c64_w1x4_s8": (16, 64, 64, 1, 4, 8),
    "t_m16_n32_c64_w1x2_s8": (16, 32, 64, 1, 2, 8),
}
TVA_MAX_SPLITS = 32
TVA_WS_CAP_FLOATS = 16 << 20   # per layer kind (64 MB of fp32 partials); shapes beyond it run DIRECT


def tva_launch_meta(var: tuple, head_dim: int) -> dict:
    """Constexpr launch parameters of ``_g4_tva_fwd`` (= kernels/tree_ctx_attn.launch_meta)."""
    bm, bn, cd, wm, wn, stages = var
    nc = head_dim // cd
    tpc = min(32, cd // 8)
    p_row = bn * 2
    p_pp = 1 if p_row >= 128 else 128 // p_row
    return dict(BLOCK_M=bm, BLOCK_N=bn, CD=cd, NC=nc, STAGES=stages, STATIC_SLOTS=(2 * nc) % stages == 0,
                WM=wm, WN=wn, NW=wm * wn, TPR=32 // tpc, TPC=tpc, KW_QK=8, KW_PV=2, P_PP=p_pp, P_MP=8 // p_pp,
                num_warps=wm * wn)


def tva_default(kind: str, mode: str, num_reqs: int, max_nodes: int, group: int, kvh: int, sms: int):
    """(variant name, splits) for one launch shape, fitted to the kernel bench
    results/kernels/20261121T221206Z-tree_ctx_attn_bench-acc008 (1K / 4K / 8K context; trees 25 / 45 / 65 nodes at
    1 / 2 / 4 requests; chains 1x13, 4x13, 8x9, 16x11, 32x9, 64x5). Splits are baked per (requests, rows) into the
    CUDA graphs and tuned for 8K (the device-side min split tokens shrinks them on short contexts). Global: 16 / 32 /
    64-row tiles by total rows (64 unless that pads a request's rows by > 25 %), splits filling one wave of SMs (one
    64-row CTA per SM). Sliding: 16-row tiles for <= 100 rows per KV head, else 32-row; ~0.68 x SMs programs."""
    rows = max_nodes * group
    total = num_reqs * rows
    if kind == "global":
        if total <= 512:
            name = "t_m16_n64_c64_w1x4_s4"
        elif total <= 1200:
            name = "t_m32_n64_c64_w2x2_s4"
        else:
            pad = (_cdiv(rows, 64) * 64 - rows) / rows
            name = "t_m64_n64_c64_w4x2_s3" if pad <= 0.25 or num_reqs >= 64 else "t_m32_n64_c64_w2x2_s4"
        progs = num_reqs * kvh * _cdiv(rows, TVA_VARIANTS[name][0])
        sp = sms // max(progs, 1)
    else:
        name = "t_m16_n64_c64_w1x4_s8" if total <= 100 else "t_m32_n64_c64_w2x2_s4"
        progs = num_reqs * kvh * _cdiv(rows, TVA_VARIANTS[name][0])
        sp = round(0.68 * sms / max(progs, 1))
    return name, max(1, min(TVA_MAX_SPLITS, sp))


def tva_attention(q, key_cache, value_cache, block_table, seq_lens, cu_q, depth, anc, out, scale, window,
                  max_nodes, num_splits, var, ws, min_split_tokens, mask):
    """Launcher (same contract as kernels/tree_ctx_attn.tva_attention; var = TVA_VARIANTS tuple; ws = (part_acc,
    part_m, part_l, counters) views for S > 1). mask 1: tree (depth / anc rows); 0: causal chain."""
    rows_total, num_heads, head_dim = q.shape
    num_reqs = block_table.shape[0]
    block_size, num_kv_heads = key_cache.shape[1], key_cache.shape[2]
    group = num_heads // num_kv_heads
    n_mb = _cdiv(max_nodes * group, var[0])
    direct = num_splits <= 1
    if direct:
        pa = pm = pl = cnt = out
        spa, spm = (0, 0, 0), (0, 0)
    else:
        pa, pm, pl, cnt = ws
        spa = (pa.stride(0), pa.stride(1), pa.stride(2))
        spm = (pm.stride(0), pm.stride(1))
    if depth is None:
        depth = cu_q
    if anc is None:
        anc = cu_q.view(-1, 1)
    _g4_tva_fwd[(n_mb, max(1, num_splits), num_reqs * num_kv_heads)](
        q, key_cache, value_cache, out, block_table, seq_lens, cu_q, depth, anc, pa, pm, pl, cnt,
        float(scale) * 1.4426950408889634, int(max(1, num_splits)), int(min_split_tokens),
        q.stride(0), q.stride(1), key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        out.stride(0), out.stride(1), block_table.stride(0), anc.stride(0),
        spa[0], spa[1], spa[2], spm[0], spm[1],
        KVH=num_kv_heads, G=group, HEAD_DIM=head_dim, WINDOW=int(window), BLOCK_SIZE=int(block_size),
        MASK=int(mask), HAS_TREE=True, DIRECT=direct, **tva_launch_meta(var, head_dim),
    )
    return out


class Compactor:
    """KV compaction over every target layer (kernels/tree_kv_compact.TreeKVCompactor, one launch per layer
    class; pointer tables built once per (layers, block-table buffers) and reused)."""

    def __init__(self, kv_caches, layer_group, block_tables, chunk: int = 1024, num_warps: int = 4):
        dev = kv_caches[0].device
        self.chunk, self.num_warps = chunk, num_warps
        self.bt_ptrs = torch.tensor([t.data_ptr() for t in block_tables], dtype=torch.int64, device=dev)
        self.bt_strides = torch.tensor([t.stride(0) for t in block_tables], dtype=torch.int64, device=dev)
        classes: dict = {}
        for kv, g in zip(kv_caches, layer_group):
            _, kvh, bs, row = kv.shape
            if kv.stride(3) != 1:
                raise RuntimeError(f"{NAME}: KV cache last dim must be contiguous")
            key = (kvh, bs, row, kv.element_size(), kv.stride(0), kv.stride(2), kv.stride(1), str(kv.dtype))
            classes.setdefault(key, []).append((kv, g))
        self.classes = []
        for (kvh, bs, row, eb, s_blk, s_slot, s_head, _), items in classes.items():
            self.classes.append((torch.tensor([kv.data_ptr() for kv, _ in items], dtype=torch.int64, device=dev),
                                 torch.tensor([g for _, g in items], dtype=torch.int32, device=dev),
                                 len(items), bs, kvh, row, eb, (s_blk, s_slot, s_head)))

    def __call__(self, ctx, path, acc_len) -> None:
        R, max_path = path.shape
        for ptrs, groups, n_layers, bs, kvh, row, eb, strides in self.classes:
            _tree_kv_compact[(R, n_layers, _cdiv(kvh * row, self.chunk))](
                ptrs, groups, self.bt_ptrs, self.bt_strides, ctx, path, acc_len,
                path.stride(0), strides[0], strides[1], strides[2],
                BLOCK_SIZE=bs, KVH=kvh, ROW=row, ELEM_BYTES=eb, MAX_PATH=max_path, CHUNK=self.chunk,
                num_warps=self.num_warps)


# ------------------------------------------------------------------------------------------------------ runtime
class _NotTree:
    def __repr__(self):
        return "NOT_TREE"


NOT_TREE = _NotTree()


class DraftPlan:
    """Attention plan of a draft layer inside a multi-row draft loop (rows grouped per request)."""
    __slots__ = ("rows",)
    pure = True

    def __init__(self, rows: int):
        self.rows = rows


class ChainPlan:
    """Attention plan of a chain-verify target layer routed to the tva kernel (causal mask, G4_TVA_CHAIN)."""
    __slots__ = ("max_q",)
    pure = True

    def __init__(self, max_q: int):
        self.max_q = max_q


class TreeStep:
    __slots__ = ("n_tree", "pure", "max_nodes", "sample_tree")

    def __init__(self, n_tree: int, pure: bool, max_nodes: int, sample_tree: bool):
        self.n_tree, self.pure, self.max_nodes, self.sample_tree = n_tree, pure, max_nodes, sample_tree

    def __repr__(self):
        return (f"TreeStep(n_tree={self.n_tree}, pure={self.pure}, max_nodes={self.max_nodes}, "
                f"sample_tree={self.sample_tree})")


def _load_trace():
    """tree_trace.Trace when G4_TREE_TRACE is set (measurement), else None (nothing imported)."""
    if not os.environ.get("G4_TREE_TRACE", "").strip():
        return None
    import importlib.util

    p = pathlib.Path(__file__).resolve().parent / "tree_trace.py"
    spec = importlib.util.spec_from_file_location("g4patch_runtime_tree_trace", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.from_env()


class TreeRuntime:
    def __init__(self, cfg: TreeConfig | None = None):
        self.cfg = cfg or TreeConfig()
        self.rows_mode = bool(self.cfg.side or self.cfg.dyn)
        if self.cfg.dyn:
            self.templates, self.sources = {}, {}
        elif self.cfg.side:
            self.templates, self.sources = {}, {}
            for n in self.cfg.budgets:
                par, src = side_template(self.cfg.depth, self.cfg.side, n, sibs=self.cfg.sibs)
                self.templates[n] = Shape([-1] + par)
                self.sources[n] = src
        else:
            self.templates = {n: Shape(leaf_template(self.cfg.depth, k)) for n, k in self.cfg.k.items()}
        self.side_R = None
        self.chain = Shape(chain_parents(MAX_NODES))
        self.trace = _load_trace()
        self.force_last_row = False  # adaptive_verify: a trimmed chain step (no uniform draft-prefill graph)
        self.budget_set = set(self.cfg.budgets)
        self.step = None            # None: capture / dummy (shape rule) | NOT_TREE | TreeStep
        self.n_draft = 0
        self.max_path = 2
        self.last = None            # (path, acc, ctx) of the step just verified with the tree sampler
        self.verified_tree = False
        self.propose_tree = False
        self.propose_fill = 0
        self.handler_n = None
        self.ctx_fallbacks = 0
        self.propose_n = 0
        self.bound = False
        self.compactor_cache = None
        self.shape_cfg: dict = {}
        self.ws: dict = {}
        self.tva_cfg: dict = {}
        self.tva_ws: dict = {}
        self.sms = 0
        self.draft_group = 0        # B while a multi-row draft loop runs (its attention calls are grouped)
        self.vocab = 262144
        self.max_tree_reqs = 0
        self.counters = None
        self.tree_steps = 0
        self.checked: set = set()

    # ---------------------------------------------------------------------------------------------- bind
    def bind(self, runner) -> None:
        import numpy as np
        if os.environ.get("G4_DRAFT_PREFILL_LAST", "").strip() != "1":
            raise RuntimeError(f"{NAME}: {ENV} needs G4_DRAFT_PREFILL_LAST=1 (draft first row from the accepted leaf)")
        spec = runner.speculator
        dev = runner.device
        cuda = torch.device(dev).type == "cuda"
        if spec is None or type(spec).__name__ != "Gemma4Speculator":
            raise RuntimeError(f"{NAME}: {ENV} needs the Gemma 4 MTP speculator, got {type(spec).__name__}")
        steps = int(runner.num_speculative_steps)
        if max(self.cfg.budgets) > steps:
            raise RuntimeError(f"{NAME}: budget {max(self.cfg.budgets)} > num_speculative_tokens {steps}")
        sc = runner.vllm_config.speculative_config
        table = getattr(sc, "num_speculative_tokens_per_batch_size", None) or []
        tree_bs = [int(hi) for lo, hi, k in table if int(k) in self.budget_set]
        if not tree_bs:
            raise RuntimeError(f"{NAME}: no entry of num_speculative_tokens_per_batch_size {table} is a tree budget "
                               f"{self.cfg.budgets}")
        chain_ks = {int(k) for _, _, k in table} - self.budget_set
        self.max_tree_reqs = max(tree_bs)
        dhq = getattr(getattr(spec, "model", None), "_g4_dhq", None)
        if dhq is None or not hasattr(dhq, "enable_stats"):
            raise RuntimeError(f"{NAME}: needs the mtp_draft_head_q runtime (G4_DRAFT_HEAD_Q) for the candidates")
        kmax = max(self.cfg.k.values())
        st = dhq.stats
        if st is None or st["depth"] < self.cfg.max_depth or st["topn"] < kmax or st["rows"] < runner.max_num_reqs:
            st = dhq.enable_stats(spec.current_draft_step, int(runner.max_num_reqs), self.cfg.max_depth, 8)
        self.dstats = st
        self.vocab = int(getattr(dhq, "V", 0) or getattr(runner, "vocab_size", 0) or 262144)
        if self.cfg.dyn:
            self._bind_dyn(runner, dev, steps)
        if self.rows_mode and self.cfg.draft_attn:
            B = self.cfg.rows_per_req
            n = self.max_tree_reqs * B
            self.draft_cu = {r: torch.arange(r + 1, dtype=torch.int32, device=dev) * B
                             for r in range(1, self.max_tree_reqs + 1)}
            self.draft_depth = torch.full((n,), -1, dtype=torch.int32, device=dev)
            self.draft_anc = torch.zeros((n, MASK_WORDS), dtype=torch.int32, device=dev)
        if self.rows_mode:
            B = self.cfg.rows_per_req
            # (spec.supports_decode_metadata_update is configured later, in set_attn: checked per propose)
            if self.max_tree_reqs * B > min(int(runner.max_num_reqs), st["rows"]):
                raise RuntimeError(f"{NAME}: {self.max_tree_reqs} requests x {B} draft rows > max_num_reqs")
            self.side_idx = {}
        mt = int(runner.max_num_tokens)
        self.depth_b = torch.zeros(mt, dtype=torch.int32, device=dev)
        self.parent_b = torch.full((mt,), -1, dtype=torch.int32, device=dev)
        self.anc_b = torch.zeros((mt, MASK_WORDS), dtype=torch.int32, device=dev)
        self.delta_b = torch.zeros(mt, dtype=torch.int64, device=dev)
        self.width = steps + 1
        self.slot_kind = np.zeros(int(runner.max_num_reqs), dtype=np.int8)
        self.slot_n = np.zeros(int(runner.max_num_reqs), dtype=np.int32)
        self.sms = torch.cuda.get_device_properties(dev).multi_processor_count if cuda else 188
        # Target attention shapes per layer type, read from the attention layers themselves (Gemma 4's HF config
        # makes head counts / head dims per-layer attributes; global config reads raise in transformers 5.x).
        self.shapes, H = layer_shapes(runner.compilation_config.static_forward_context)
        nmax = max(self.cfg.budgets) + 1
        self.shape_cfg = {}
        self.ws = {}
        for kind, (kvh, hd, hq) in self.shapes.items():
            group = hq // kvh
            need_acc = need_ml = need_cnt = 0
            for r in range(1, self.max_tree_reqs + 1):
                for n in range(2, nmax + 1):
                    var, sp, _ = self._shape(kind, r, n, group, kvh, hd)
                    if sp > 1:
                        rp = rows_padded(n, group, var[0])
                        need_acc = max(need_acc, r * kvh * (sp + 1) * rp * hd)
                        need_ml = max(need_ml, r * kvh * (sp + 1) * rp)
                        need_cnt = max(need_cnt, r * kvh * _cdiv(n * group, var[0]) * (hd // var[3]))
            if need_acc:
                # flat buffers viewed per launch; counters start at zero and every launch leaves them at zero
                self.ws[kind] = (torch.empty(need_acc, dtype=torch.float32, device=dev),
                                 torch.empty(need_ml, dtype=torch.float32, device=dev),
                                 torch.empty(need_ml, dtype=torch.float32, device=dev),
                                 torch.zeros(need_cnt, dtype=torch.int32, device=dev))
        self._bind_tva(int(runner.max_num_reqs), nmax, dev)
        # host -> device staging for the per-step tree rows (pinned: the copy never blocks the host)
        self.stage_host = torch.zeros((mt, 3 + MASK_WORDS), dtype=torch.int32)
        if cuda:
            self.stage_host = self.stage_host.pin_memory()
        self.stage_dev = torch.zeros((mt, 3 + MASK_WORDS), dtype=torch.int32, device=dev)
        self.rows_key = None
        self.counters = {"acc": torch.zeros((), dtype=torch.int64, device=dev),
                         "sib": torch.zeros((), dtype=torch.int64, device=dev),
                         "reqs": torch.zeros((), dtype=torch.int64, device=dev),
                         "hist": torch.zeros(self.width, dtype=torch.int64, device=dev)}
        self.bound = True
        logger.info("g4bench tree_spec: budgets %s (k %s, depth %d, side %d) at batch sizes <= %d; chain counts "
                    "%s; attention variants %s, splits %s, min split tokens %s; workspace floats %s",
                    self.cfg.budgets, self.cfg.k, self.cfg.depth, self.cfg.side, self.max_tree_reqs,
                    sorted(chain_ks), self.cfg.variant, self.cfg.splits, self.cfg.min_split_tokens,
                    {k: v[0].numel() for k, v in self.ws.items()})

    def _bind_tva(self, max_reqs: int, nmax: int, dev) -> None:
        """Flat tva partial buffers per layer kind, sized for every (requests, rows) shape the tree (G4_TREE_TVA)
        and chain (G4_TVA_CHAIN) paths can launch; a shape needing more than TVA_WS_CAP_FLOATS runs DIRECT."""
        self.tva_cfg, self.tva_ws = {}, {}
        if not (self.cfg.tva or self.cfg.tva_chain):
            return
        if gluon is None:
            raise RuntimeError(f"{NAME}: G4_TREE_TVA / G4_TVA_CHAIN need Gluon: {GLUON_ERROR}")
        for kind, (kvh, hd, hq) in self.shapes.items():
            group = hq // kvh
            shapes = []
            if kind in self.cfg.tva:
                shapes += [("tree", r, n) for r in range(1, self.max_tree_reqs + 1) for n in range(2, nmax + 1)]
            if kind in self.cfg.tva_chain:
                shapes += [("chain", r, n) for r in range(self.cfg.tva_chain_min_reqs, max_reqs + 1)
                           for n in range(2, self.cfg.tva_chain_max_q + 1)]
            need = [0, 0, 0]
            for mode, r, n in shapes:
                var, sp = self._tva_shape(kind, mode, r, n, group, kvh)
                if sp > 1:
                    rp = rows_padded(n, group, var[0])
                    n_acc = r * kvh * sp * rp * hd
                    if n_acc <= TVA_WS_CAP_FLOATS:
                        need = [max(need[0], n_acc), max(need[1], r * kvh * sp * rp),
                                max(need[2], r * kvh * _cdiv(n * group, var[0]))]
            if need[0]:
                self.tva_ws[kind] = (torch.empty(need[0], dtype=torch.float32, device=dev),
                                     torch.empty(need[1], dtype=torch.float32, device=dev),
                                     torch.empty(need[1], dtype=torch.float32, device=dev),
                                     torch.zeros(need[2], dtype=torch.int32, device=dev))
        logger.info("g4bench tree_spec: tva attention on tree %s / chain %s layers (chain: >= %d requests, q_len "
                    "<= %d); workspace floats %s", sorted(self.cfg.tva), sorted(self.cfg.tva_chain),
                    self.cfg.tva_chain_min_reqs, self.cfg.tva_chain_max_q,
                    {k: v[0].numel() for k, v in self.tva_ws.items()})

    def _tva_shape(self, kind, mode, R, max_nodes, group, kvh):
        """(variant tuple, splits) for one tva launch shape; cached (host only)."""
        key = (kind, mode, R, max_nodes)
        hit = self.tva_cfg.get(key)
        if hit is not None:
            return hit
        name, sp = tva_default(kind, mode, R, max_nodes, group, kvh, self.sms or 188)
        name = self.cfg.tva_variant[kind] or name
        if self.cfg.tva_splits[kind]:
            sp = self.cfg.tva_splits[kind]
        self.tva_cfg[key] = (TVA_VARIANTS[name], sp)
        return self.tva_cfg[key]

    def _tva_workspace(self, kind, R, max_nodes, group, kvh, hd, var, sp):
        """Views into the flat per-kind tva buffers for one launch, or None (run DIRECT)."""
        w = self.tva_ws.get(kind)
        if w is None:
            return None
        rp = rows_padded(max_nodes, group, var[0])
        bh = R * kvh
        n_acc, n_ml, n_cnt = bh * sp * rp * hd, bh * sp * rp, bh * _cdiv(max_nodes * group, var[0])
        if n_acc > w[0].numel() or n_ml > w[1].numel() or n_cnt > w[3].numel():
            return None
        return (w[0][:n_acc].view(bh, sp, rp, hd), w[1][:n_ml].view(bh, sp, rp), w[2][:n_ml].view(bh, sp, rp),
                w[3])

    def _bind_dyn(self, runner, dev, steps) -> None:
        """Persistent buffers of the dynamic tree (captured by the draft graphs / read by the verify gather)."""
        mr, nb = int(runner.max_num_reqs), steps + 1
        MR, B, C = self.max_tree_reqs, self.cfg.beam, self.cfg.cands
        nmax = max(self.cfg.budgets)
        self.nb = nb
        i32 = dict(dtype=torch.int32, device=dev)
        # per request slot (+ one virtual chain row at index mr) topology of the drafts it carries
        self.par_s = torch.full((mr + 1, nb), -1, **i32)
        self.dep_s = torch.zeros((mr + 1, nb), **i32)
        self.anc_s = torch.zeros((mr + 1, nb, MASK_WORDS), **i32)
        chain = Shape(chain_parents(nb))
        self.par_s[mr] = torch.from_numpy(chain.parent).to(dev)
        self.dep_s[mr] = torch.from_numpy(chain.depth).to(dev)
        self.anc_s[mr] = torch.from_numpy(chain.anc).to(dev)
        self.chain_slot = mr
        self.cand_tok = torch.zeros((MR, C), dtype=torch.int64, device=dev)
        self.cand_par = torch.zeros((MR, C), dtype=torch.int64, device=dev)
        self.cand_score = torch.full((MR, C), float("-inf"), dtype=torch.float32, device=dev)
        self.cand_dep = torch.ones((MR, C), dtype=torch.int64, device=dev)
        self.row_score = torch.zeros(MR * B, dtype=torch.float32, device=dev)
        self.row_node = torch.zeros(MR * B, dtype=torch.int64, device=dev)
        self.sel_tok = torch.zeros((MR, nmax), dtype=torch.int64, device=dev)
        self.sel_par = torch.full((MR, nmax + 1), -1, **i32)
        self.sel_dep = torch.zeros((MR, nmax + 1), **i32)
        self.sel_anc = torch.zeros((MR, nmax + 1, MASK_WORDS), **i32)
        own = torch.zeros((nmax + 1, MASK_WORDS), dtype=torch.int64)
        for i in range(nmax + 1):
            own[i, i // 32] = 1 << (i % 32)
        self.own_bits = own.to(dev)
        self.flat_dev = torch.zeros(int(runner.max_num_tokens), dtype=torch.int64, device=dev)
        self.flat_host = torch.zeros(int(runner.max_num_tokens), dtype=torch.int64)
        if torch.device(dev).type == "cuda":
            self.flat_host = self.flat_host.pin_memory()
        self.flat_key = None
        if self.trace is not None:
            self.trace.bind(MR, nmax, mr, dev)

    def _shape(self, kind, R, max_nodes, group, kvh, hd):
        """(variant tuple, splits, min split tokens) for one launch shape; cached (host only, no device work)."""
        key = (kind, R, max_nodes)
        hit = self.shape_cfg.get(key)
        if hit is not None:
            return hit
        name, sp = self.cfg.variant[kind], self.cfg.splits[kind]
        row = next((e for e in SHAPE_TABLE.get((kind, R), ()) if max_nodes <= e[0]), None)
        if not name:
            name = row[1] if row is not None else ("g_m32_n32_d512" if kind == "global" else "s_m32_n32_d256")
        if name not in VARIANTS or not name.startswith(kind[0] + "_"):
            raise ValueError(f"{NAME}: unknown {kind} variant {name!r}; known: {sorted(VARIANTS)}")
        var = VARIANTS[name]
        if sp == "table":
            sp = str(row[2]) if row is not None else "auto"
        s_ = int(sp) if sp != "auto" else auto_splits(R, kvh, max_nodes, group, hd, var, self.sms)
        mp = self.cfg.min_split_tokens
        if mp is None:
            mp = row[3] if row is not None else 128
        self.shape_cfg[key] = (var, s_, mp)
        return var, s_, mp

    def _workspace(self, kind, R, max_nodes, group, kvh, hd, var, sp):
        """SPLIT-mode views into the flat per-kind buffers, or None (DIRECT) if they would not fit."""
        w = self.ws.get(kind)
        if w is None:
            return None
        rp = rows_padded(max_nodes, group, var[0])
        bh = R * kvh
        n_acc, n_ml = bh * (sp + 1) * rp * hd, bh * (sp + 1) * rp
        n_cnt = bh * _cdiv(max_nodes * group, var[0]) * (hd // var[3])
        if n_acc > w[0].numel() or n_ml > w[1].numel() or n_cnt > w[3].numel():
            return None
        return (w[0][:n_acc].view(bh, sp + 1, rp, hd), w[1][:n_ml].view(bh, sp + 1, rp),
                w[2][:n_ml].view(bh, sp + 1, rp), w[3])

    # ---------------------------------------------------------------------------------------------- inputs
    def inputs(self, runner, input_batch) -> None:
        import numpy as np
        self.verified_tree = False
        self.last = None
        nd = input_batch.num_draft_tokens_per_req
        if nd is None or not input_batch.num_draft_tokens:
            self.step = NOT_TREE
            self.n_draft = 0
            return
        n = int(input_batch.num_reqs)
        nd = np.asarray(nd[:n])
        has = nd > 0
        n_d = int(has.sum())
        idx = np.asarray(input_batch.idx_mapping_np[:n])
        if not has[:n_d].all():
            if self.slot_kind[idx[has]].any():
                raise RuntimeError(f"{NAME}: draft requests do not lead the batch ({nd.tolist()})")
            self.step = NOT_TREE
            self.n_draft = 0
            return
        kinds = self.slot_kind[idx[:n_d]]
        if not (kinds.any() or np.isin(nd[:n_d], self.cfg.budgets).any()):
            self.step = NOT_TREE
            self.n_draft = 0
            return
        qlen = np.asarray(input_batch.num_scheduled_tokens[:n_d])
        if (qlen != nd[:n_d] + 1).any():
            raise RuntimeError(f"{NAME}: query lengths {qlen.tolist()} != drafts + 1 {(nd[:n_d] + 1).tolist()}")
        if int(qlen.max()) > MAX_NODES:
            raise RuntimeError(f"{NAME}: {int(qlen.max())} query rows > {MAX_NODES}")
        ns_ = self.slot_n[idx[:n_d]]
        rows = int(qlen.sum())
        if self.cfg.dyn:
            self._inputs_dyn(runner, idx[:n_d], kinds, qlen, rows)
            self.n_draft = n_d
            self.max_path = int(max(self.cfg.max_depth + 1, int(qlen[kinds == 0].max()) if (kinds == 0).any() else 0))
            self.step = TreeStep(n_tree=n_d, pure=n_d == n, max_nodes=int(qlen.max()),
                                 sample_tree=bool(kinds.any()))
            return
        key = (kinds.tobytes(), ns_.tobytes(), qlen.tobytes())
        if key != self.rows_key:
            # Rows changed (batch composition / budget): one pinned non-blocking copy, then device-side splits.
            # Steady state (same requests' shapes step after step) skips this: the buffers already hold the rows.
            dep, par, anc, delta = step_rows(kinds, ns_, qlen, self.templates, self.chain)
            h = self.stage_host[:rows].numpy()
            h[:, 0] = dep
            h[:, 1] = par
            h[:, 2] = delta
            h[:, 3:] = anc
            d = self.stage_dev[:rows]
            d.copy_(self.stage_host[:rows], non_blocking=True)
            self.depth_b[:rows].copy_(d[:, 0])
            self.parent_b[:rows].copy_(d[:, 1])
            self.delta_b[:rows].copy_(d[:, 2])
            self.anc_b[:rows].copy_(d[:, 3:])
            self.rows_key = key
            self.rows_any_delta = bool(delta.any())
            self.rows_max_path = int(dep.max()) + 1
        if self.rows_any_delta:
            pos = runner.input_buffers.positions
            pos[:rows].sub_(self.delta_b[:rows])
        self.max_path = self.rows_max_path  # accepted path length bound (root + deepest node)
        self.step = TreeStep(n_tree=n_d, pure=n_d == n, max_nodes=int(qlen.max()), sample_tree=bool(kinds.any()))

    def _inputs_dyn(self, runner, slots, kinds, qlen, rows) -> None:
        """Dynamic trees: verify rows gathered on the device from the per-slot topology buffers (virtual chain row
        for chain-drafted requests); the (slot, node) row index is restaged only when the batch shape changes."""
        import numpy as np
        key = (slots.tobytes(), kinds.tobytes(), qlen.tobytes())
        if key != self.flat_key:
            base = np.where(kinds > 0, slots, self.chain_slot).astype(np.int64) * self.nb
            flat = np.concatenate([b + np.arange(int(t), dtype=np.int64) for b, t in zip(base, qlen)])
            self.flat_host[:rows].numpy()[:] = flat
            self.flat_dev[:rows].copy_(self.flat_host[:rows], non_blocking=True)
            self.flat_key = key
        f = self.flat_dev[:rows]
        dep = self.dep_s.view(-1)[f]
        self.depth_b[:rows].copy_(dep)
        self.parent_b[:rows].copy_(self.par_s.view(-1)[f])
        self.anc_b[:rows].copy_(self.anc_s.view(-1, MASK_WORDS)[f])
        pos = runner.input_buffers.positions
        pos[:rows].sub_(torch.remainder(f, self.nb) - dep.long())

    # ---------------------------------------------------------------------------------------------- attention
    def attn_plan(self, impl, layer, md):
        if getattr(layer, "kv_sharing_target_layer_name", None):
            # draft (Q-only, KV-shared) layers: only inside a multi-row draft loop, and only when enabled
            if self.draft_group and self.cfg.draft_attn:
                return DraftPlan(self.draft_group)
            return None
        st = self.step
        if st is NOT_TREE:
            return self._chain_plan(impl, md)
        if st is None:  # CUDA-graph capture / warmup / dummy batches: shape rule
            mq = int(md.max_query_len)
            if mq - 1 not in self.budget_set:
                return self._chain_plan(impl, md)
            return TreeStep(n_tree=int(md.seq_lens.shape[0]), pure=True, max_nodes=mq, sample_tree=False)
        return st

    def _chain_plan(self, impl, md):
        """G4_TVA_CHAIN: a non-tree target step whose every request has 2..max_q query rows (chain verify; causal
        attention is exact for any q_len <= max_q, so short prefills in the batch are fine) and at least min_reqs
        requests runs the tva kernel with the causal mask. Depends only on (layer kind, max_query_len, padded
        request count), which are fixed per CUDA graph, so capture and replay route alike."""
        if not self.cfg.tva_chain:
            return None
        sw = getattr(impl, "sliding_window", None)
        kind = "sliding" if sw is not None and sw[0] is not None and sw[0] >= 0 else "global"
        if kind not in self.cfg.tva_chain:
            return None
        mq = int(md.max_query_len)
        if not 2 <= mq <= self.cfg.tva_chain_max_q or int(md.seq_lens.shape[0]) < self.cfg.tva_chain_min_reqs:
            return None
        return ChainPlan(mq)

    def attn_run(self, plan, impl, query, key_cache, value_cache, output, md) -> None:
        q = query if query.dim() == 3 else query.view(query.shape[0], -1, key_cache.shape[-1])
        out = output if output.dim() == 3 else output.view(output.shape[0], q.shape[1], q.shape[2])
        if isinstance(plan, DraftPlan):
            return self._draft_attn(plan, impl, q, key_cache, value_cache, out, md)
        head_dim = q.shape[2]
        kvh = key_cache.shape[2]
        group = q.shape[1] // kvh
        sw = getattr(impl, "sliding_window", (-1, -1))
        window = int(sw[0]) + 1 if sw is not None and sw[0] >= 0 else 0
        kind = "sliding" if window else "global"
        key = (kind, head_dim, kvh, str(key_cache.dtype), str(q.dtype))
        if key not in self.checked:
            bad = []
            if key_cache.dtype != q.dtype:
                bad.append(f"KV cache {key_cache.dtype} vs query {q.dtype}")
            for a in ("alibi_slopes", "sinks"):
                if getattr(impl, a, None) is not None:
                    bad.append(a)
            if getattr(impl, "logits_soft_cap", 0):
                bad.append("attention softcap")
            if window and window <= MAX_NODES:
                bad.append(f"window {window} <= {MAX_NODES}")
            if bad:
                raise RuntimeError(f"{NAME}: tree attention unsupported on this layer: {', '.join(bad)}")
            self.checked.add(key)
            logger.info("g4bench tree_spec: tree verify attention on %s layers (head_dim %d, %d KV heads, window %d)",
                        kind, head_dim, kvh, window)
        if isinstance(plan, ChainPlan) or kind in self.cfg.tva:
            chain = isinstance(plan, ChainPlan)
            R = int(md.seq_lens.shape[0]) if plan.pure else plan.n_tree
            n = plan.max_q if chain else plan.max_nodes
            var, s = self._tva_shape(kind, "chain" if chain else "tree", R, n, group, kvh)
            ws = self._tva_workspace(kind, R, n, group, kvh, head_dim, var, s) if s > 1 else None
            if ws is None:
                s = 1
            mp = self.cfg.min_split_tokens if self.cfg.min_split_tokens is not None else 128
            tva_attention(q, key_cache, value_cache, md.block_table[:R], md.seq_lens[:R],
                          md.query_start_loc[:R + 1], None if chain else self.depth_b,
                          None if chain else self.anc_b, out, impl.scale, window, n, s, var, ws, mp,
                          0 if chain else 1)
            return
        R = int(md.seq_lens.shape[0]) if plan.pure else plan.n_tree
        var, s, min_split = self._shape(kind, R, plan.max_nodes, group, kvh, head_dim)
        ws = self._workspace(kind, R, plan.max_nodes, group, kvh, head_dim, var, s) if s > 1 else None
        if ws is None:
            s = 1
        tree_verify_attention(q, key_cache, value_cache, md.block_table[:R], md.seq_lens[:R],
                              md.query_start_loc[:R + 1], self.depth_b, self.anc_b, out, impl.scale, window,
                              plan.max_nodes, s, var, ws, min_split)

    def _draft_attn(self, plan, impl, q, key_cache, value_cache, out, md) -> None:
        """Draft rows r * B + b (b < B) of request r: one tree of B nodes with no tree keys; seq_len p + 1 + B so
        the kernel's context is [0, p + 1) and depth -1 puts every row at position p. Rows past R * B (CUDA-graph
        padding of a multi-row batch) are not computed (they are never read)."""
        B = plan.rows
        R = min(int(md.seq_lens.shape[0]) // B, self.max_tree_reqs)
        if R == 0:
            return
        head_dim = q.shape[2]
        kvh = key_cache.shape[2]
        group = q.shape[1] // kvh
        sw = getattr(impl, "sliding_window", (-1, -1))
        window = int(sw[0]) + 1 if sw is not None and sw[0] >= 0 else 0
        kind = "sliding" if window else "global"
        var, sp, min_split = self._shape(kind, R, B, group, kvh, head_dim)
        ws = self._workspace(kind, R, B, group, kvh, head_dim, var, sp) if sp > 1 else None
        if ws is None:
            sp = 1
        seq = md.seq_lens[:R * B:B] + B
        tree_verify_attention(q, key_cache, value_cache, md.block_table[:R * B:B], seq, self.draft_cu[R],
                              self.draft_depth, self.draft_anc, out, impl.scale, window, B, sp, var, ws, min_split,
                              has_tree=False)

    # ---------------------------------------------------------------------------------------------- sampling
    def sample(self, runner, logits, input_batch, invalid_drafts):
        st = self.step
        if not isinstance(st, TreeStep) or not st.sample_tree:
            return None
        if invalid_drafts is not None:
            raise RuntimeError(f"{NAME}: structured-output requests in a tree step")
        import numpy as np
        from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
        from vllm.v1.worker.gpu.metrics.logits import get_num_nans
        from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
        from vllm.v1.worker.gpu.sample.output import SamplerOutput
        sampler = runner.sampler
        ss = sampler.sampling_states
        li = input_batch.logits_indices
        num_nans = get_num_nans(logits) if sampler.compute_nans else None
        # Exactly the plain greedy path: temperature 0 -> plain argmax inside vLLM's own sampling kernel.
        argmax = gumbel_sample(logits, input_batch.expanded_idx_mapping, ss.temperature.gpu, ss.seeds.gpu,
                               input_batch.positions[li], apply_temperature=False, is_drafting=False,
                               use_fp64=sampler.use_fp64_gumbel)
        tok = input_batch.input_ids[li]
        R = int(input_batch.num_reqs)
        W = self.width
        dev = logits.device
        sampled = torch.empty((R, W), dtype=torch.int64, device=dev)
        num_sampled = torch.empty(R, dtype=torch.int32, device=dev)
        path = torch.zeros((R, W), dtype=torch.int32, device=dev)
        acc = torch.empty(R, dtype=torch.int32, device=dev)
        cu_q = input_batch.query_start_loc
        _tree_accept[(R,)](argmax, tok, input_batch.cu_num_logits, cu_q, self.parent_b, sampled, num_sampled, path,
                           acc, sampled.stride(0), path.stride(0), W=W, NPAD=triton.next_power_of_2(max(W, 2)))
        if self.trace is not None and self.n_draft:
            idx_np = np.asarray(input_batch.idx_mapping_np[:self.n_draft])
            ns = np.where(self.slot_kind[idx_np] > 0, self.slot_n[idx_np], 0)
            acc, num_sampled = self.trace.truncate(input_batch.idx_mapping, idx_np, ns, path, acc, num_sampled)
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled, input_batch.seq_lens, input_batch.cu_num_logits, input_batch.idx_mapping,
            runner.req_states.prefill_len.gpu)
        acc = torch.where(num_sampled > 0, acc, 0)  # non-final prefill chunks move nothing
        ctx = (input_batch.seq_lens[:R] - (cu_q[1:R + 1] - cu_q[:R])).to(torch.int32)
        self.last = (path, acc.to(torch.int32).contiguous(), ctx.contiguous())
        self.verified_tree = True
        self._count(path, acc)
        logprobs = self._logprobs(sampler, logits, input_batch, sampled, num_sampled, path, acc)
        return SamplerOutput(sampled_token_ids=sampled, logprobs_tensors=logprobs, num_nans=num_nans,
                             num_sampled=num_sampled, num_rejected=num_rejected)

    def _logprobs(self, sampler, logits, input_batch, sampled, num_sampled, path, acc):
        """Top-k logprobs of the emitted tokens, in the rejection sampler's format: logits row cu + k of request r
        must be the one that emitted token k, i.e. the logits of path node p_k (a chain has p_k = k). Permute the
        rows (one gather, only when a request asked for logprobs), then the same flatten + compute_topk_scores."""
        from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
        k_max = sampler.sampling_states.max_num_logprobs(input_batch.idx_mapping_np)
        if k_max == NO_LOGPROBS:
            return None
        from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import _flatten_sampled_kernel
        n_logits = logits.shape[0]
        R, W = path.shape
        cu = input_batch.cu_num_logits
        dev = logits.device
        k = torch.arange(W, device=dev)
        start = cu[:R].long()[:, None]
        dst = start + k[None, :]
        ok = (k[None, :] <= acc.long()[:, None]) & (dst < cu[1:R + 1].long()[:, None])
        perm = torch.arange(n_logits + 1, device=dev)
        perm.scatter_(0, torch.where(ok, dst, n_logits).reshape(-1), torch.where(ok, start + path.long(), n_logits)
                      .reshape(-1))
        rows = logits[perm[:n_logits]]
        flat = torch.zeros(n_logits, dtype=sampled.dtype, device=dev)
        _flatten_sampled_kernel[(R,)](flat, sampled, sampled.stride(0), num_sampled, cu, num_warps=1)
        cu_gen = input_batch.cu_num_logits_np.tolist() if n_logits != R else None
        return compute_topk_scores(rows, k_max, flat, cu_gen,
                                   logits_mode=sampler.logprobs_mode in ("raw_logits", "processed_logits"))

    def _count(self, path, acc) -> None:
        nd = self.n_draft
        if not nd or not self.cfg.log_every:
            return
        c = self.counters
        a = acc[:nd].long()
        leaf = path[:nd].gather(1, a[:, None]).squeeze(1)
        c["acc"] += a.sum()
        c["sib"] += (leaf > self.cfg.depth).sum()
        c["reqs"] += nd
        c["hist"].index_add_(0, a.clamp(max=self.width - 1), torch.ones_like(a))
        self.tree_steps += 1
        if self.tree_steps % self.cfg.log_every == 0:
            reqs = max(int(c["reqs"]), 1)
            hist = c["hist"].tolist()
            logger.info("g4bench tree_spec: %s", {
                "tree_steps": self.tree_steps, "request_steps": reqs, "context_fallbacks": self.ctx_fallbacks,
                "mean_accepted": round(int(c["acc"]) / reqs, 4),
                "sibling_accept_rate": round(int(c["sib"]) / reqs, 4),
                "accepted_hist": hist[:max([0] + [i for i, x in enumerate(hist) if x]) + 1]})

    # ---------------------------------------------------------------------------------------------- compaction
    def compact(self, runner, input_batch, attn_metadata) -> None:
        last = self.last
        self.step = None
        if last is None:
            return
        path, acc, ctx = last
        comp = self._compactor(runner, attn_metadata)
        if comp is not None:
            comp(ctx, path[:, :max(2, min(self.max_path, path.shape[1]))], acc)

    def _compactor(self, runner, attn_metadata):
        if not isinstance(attn_metadata, dict) or not attn_metadata:
            raise RuntimeError(f"{NAME}: no per-layer attention metadata to compact with")
        hit = self.compactor_cache
        if hit is not None:
            comp, probes = hit
            # block tables are persistent buffers: re-validate one layer per table, not all 48
            if all(getattr(attn_metadata.get(n), "block_table", None) is not None
                   and attn_metadata[n].block_table.data_ptr() == ptr for n, ptr in probes):
                return comp
        draft = set(getattr(runner.speculator, "draft_attn_layer_names", ()) or ())
        ctxd = runner.compilation_config.static_forward_context
        names, caches, tables = [], [], []
        for name in sorted(attn_metadata):
            md = attn_metadata[name]
            layer = ctxd.get(name)
            if (name in draft or layer is None or getattr(layer, "kv_sharing_target_layer_name", None)
                    or getattr(md, "block_table", None) is None):
                continue
            kv = layer.kv_cache
            if isinstance(kv, (list, tuple)):
                kv = kv[0]
            names.append(name)
            caches.append(kv)
            tables.append(md.block_table)
            shadow = getattr(layer, "_g4_dkv_shadow", None)  # draft_kv_fp8: keep the draft's FP8 copy in step
            if shadow is not None:
                names.append(name + "#g4_dkv")
                caches.append(shadow)
                tables.append(md.block_table)
        uniq, group, probes = {}, [], []
        for n, t in zip(names, tables):
            k = (t.data_ptr(), t.stride(0))
            if k not in uniq:
                uniq[k] = len(uniq)
                probes.append((n, t.data_ptr()))
            group.append(uniq[k])
        first = {}
        for t, g in zip(tables, group):
            first.setdefault(g, t)
        comp = Compactor(caches, group, [first[g] for g in range(len(first))])
        self.compactor_cache = (comp, probes)
        logger.info("g4bench tree_spec: KV compaction over %d target layers, %d block tables, %d layer classes",
                    len(caches), len(first), len(comp.classes))
        return comp

    # ---------------------------------------------------------------------------------------------- draft
    def draft_steps(self, runner, input_batch, num_spec):
        import numpy as np
        self.propose_tree = False
        self.propose_fill = 0
        self.handler_n = None
        if int(num_spec or 0) not in self.budget_set:
            return None
        n = int(input_batch.num_reqs)
        idx = np.asarray(input_batch.idx_mapping_np[:n])
        sampler = runner.sampler
        ss = sampler.sampling_states
        why = None
        if n > self.max_tree_reqs:
            why = f"{n} requests > {self.max_tree_reqs}"
        elif np.any(ss.temperature.np[idx] != 0.0):
            why = "non-greedy request"
        elif np.any(sampler.needs_logits_processing[idx]):
            why = "logits processing (penalties / bias / min tokens ...)"
        elif getattr(input_batch, "has_structured_output_reqs", False):
            why = "structured output"
        elif self.rows_mode and not getattr(runner.speculator, "supports_decode_metadata_update", False):
            why = "side chains need the fused draft decode loop (draft attention cannot update metadata in place)"
        ctx = self._batch_ctx(input_batch, n)
        if why is None and ctx > self.cfg.max_ctx:
            why = f"context {ctx} > G4_TREE_MAX_CTX {self.cfg.max_ctx}"
            self.ctx_fallbacks += 1
        if why is not None:
            # The scheduler already expects num_spec drafts and only depth-D draft loops exist (graphs / side
            # loop): draft the D-deep chain and pad columns D..N-1 with valid ids (verified as a chain by the
            # upstream rejection sampler; a pad accepted there is still a correct target token).
            _once(logging.INFO if why.startswith("context") else logging.WARNING, ("ineligible", why.split()[0]),
                  "%s: tree budget %d but %s; %d-deep chain for such steps (the scheduler is told %d drafts)", NAME,
                  int(num_spec), why, self.cfg.depth, self.cfg.depth)
            self.propose_fill = int(num_spec)
            self.handler_n = self.cfg.depth  # the scheduler sees D drafts: the next verify is a plain chain
            return self.cfg.depth
        if self.cfg.mid_ctx and ctx > self.cfg.mid_ctx and self.cfg.mid_budget < int(num_spec):
            self.handler_n = self.cfg.mid_budget
            if self.cfg.mid_budget in self.budget_set:
                # propose as that budget: its own tree (the dynamic selection picks the best mid_budget nodes) and
                # its captured draft graphs; the scheduler is told the same count
                num_spec = self.cfg.mid_budget
            # else: the scheduler is told mid_budget drafts = a prefix of the tree (topological order)
        self.propose_tree = True
        self.propose_n = int(num_spec)
        # leaf mode: D draft passes (graphs captured for D); side mode: the budget selects the side-chain graphs
        return int(num_spec) if self.rows_mode else self.cfg.depth

    @staticmethod
    def _batch_ctx(input_batch, n) -> int:
        """Longest request of the batch (tokens incl. this step; host values only, no device sync)."""
        ub = getattr(input_batch, "seq_lens_cpu_upper_bound", None)
        if ub is None or n == 0:
            return 0
        return int(ub[:n].max())

    def handler_count(self, runner, num_spec):
        return self.handler_n if num_spec and self.handler_n else None

    def proposed(self, runner, input_batch, draft_tokens, num_spec) -> None:
        n = int(input_batch.num_reqs)
        idx = input_batch.idx_mapping_np[:n]
        if not self.propose_tree:
            self.slot_kind[idx] = 0
            if self.propose_fill:  # D-deep chain fallback: valid pad ids (the chain's last token) in D..N-1
                D, N = self.cfg.depth, self.propose_fill
                draft_tokens[:n, D:N] = draft_tokens[:n, D - 1:D]
                self.propose_fill = 0
            return
        D, N = self.cfg.depth, self.propose_n
        if self.cfg.side:  # side_restore already wrote the N node tokens
            self.slot_kind[idx] = 1
            self.slot_n[idx] = N
            return
        if self.cfg.dyn:  # side_restore wrote the tokens; the topology goes to the request slots (device)
            sl = input_batch.idx_mapping[:n]
            self.par_s[sl, :N + 1] = self.sel_par[:n, :N + 1]
            self.dep_s[sl, :N + 1] = self.sel_dep[:n, :N + 1]
            self.anc_s[sl, :N + 1] = self.sel_anc[:n, :N + 1]
            if self.trace is not None:
                self.trace.proposed(sl, n, N)
            self.slot_kind[idx] = 2
            self.slot_n[idx] = N
            return
        k = N // D
        ids = self.dstats["ids"][:n, :D, 1:k].to(draft_tokens.dtype)
        chain = draft_tokens[:n, :D]
        ids = torch.where(ids < 0, chain[:, :, None].expand_as(ids), ids)  # missing candidate -> duplicate (inert)
        draft_tokens[:n, D:N] = ids.reshape(n, D * (k - 1))
        self.slot_kind[idx] = 1
        self.slot_n[idx] = N

    def fix_prefill(self, spec, input_batch, num_reqs) -> None:
        """Inside propose, after prepare_prefill_inputs: point each tree request's draft row at its accepted leaf
        (row q0 + p_a) with the bonus token as input and position ctx + a."""
        if not self.verified_tree or self.last is None:
            return
        path, acc, ctx = self.last
        R = int(num_reqs)
        dev = path.device
        lti = spec.last_token_indices
        buf = spec.input_buffers
        old = lti[:R].clone()
        qs = input_batch.query_start_loc[:R].long()
        leaf = path[:R].gather(1, acc[:R].long()[:, None]).squeeze(1).long()
        is_tree = torch.arange(R, device=dev) < self.n_draft
        rows = torch.where(is_tree, qs + leaf, old)
        bonus = buf.input_ids[old]
        pos = torch.where(is_tree, (ctx[:R] + acc[:R]).to(buf.positions.dtype), buf.positions[old])
        buf.input_ids[rows] = bonus
        buf.positions[rows] = pos
        lti[:R] = rows

    def prefill_last_row(self) -> bool:
        return self.verified_tree or self.force_last_row

    # ---------------------------------------------------------------------------------------------- side chains
    def is_side_budget(self, k) -> bool:
        """Budgets drafted with several rows per request (side chains or the dynamic tree)."""
        return self.rows_mode and int(k or 0) in self.budget_set

    def side_expand(self, spec, input_batch, num_reqs, num_spec):
        """Inside propose, after prepare_decode_inputs: R requests -> R x B draft rows for passes 1..D-1 (row
        r * B + b); pass-1 inputs: row 0 = chain node 1, row 1 = the root's rank-2 candidate (sibling at depth 1,
        start of the first side chain), idle rows copy row 0. Every row of a request: its position, seq_len,
        block-table row, request slot. Returns the row count (or num_reqs when this is not a side-chain step)."""
        if not (self.propose_tree and self.is_side_budget(num_spec)):
            return num_reqs
        R, B = int(num_reqs), self.cfg.rows_per_req
        rows = R * B
        self.side_R = R
        buf = spec.input_buffers
        rep_ = lambda t: t[:R].repeat_interleave(B, dim=0)  # noqa: E731 - gathers first (no aliasing)
        spec.idx_mapping[:rows] = rep_(spec.idx_mapping)
        spec.idx_mapping[rows:] = -1
        buf.positions[:rows] = rep_(buf.positions)
        buf.seq_lens[:rows] = rep_(buf.seq_lens)
        buf.seq_lens[rows:] = 0
        qsl = buf.query_start_loc
        qsl.copy_(torch.arange(qsl.shape[0], dtype=qsl.dtype, device=qsl.device).clamp_(max=rows))
        spec.sample_src_positions[:rows] = rep_(spec.sample_src_positions)
        if self.cfg.dyn:
            tok = self._dyn_expand(R)
            buf.input_ids[:rows] = tok.reshape(-1).to(buf.input_ids.dtype)
            spec.hidden_states[:rows] = rep_(spec.hidden_states)
            for t in spec.block_tables.input_block_tables:
                t[:rows] = rep_(t)
            self.side_batch, self.side_ub = input_batch, input_batch.seq_lens_cpu_upper_bound
            input_batch.seq_lens_cpu_upper_bound = self.side_ub[:R].repeat_interleave(B)
            return rows
        chain1 = spec.draft_tokens[:R, 0]
        tok = chain1[:, None].expand(R, B).clone()
        for rho in range(1, self.cfg.sibs + 1):  # pass 1 starts the side chains of origin depth 1
            cand = self.dstats["ids"][:R, 0, rho].to(chain1.dtype)
            tok[:, side_row(1, rho, self.cfg.side)] = torch.where(cand >= 0, cand, chain1)
        tok = torch.where((tok >= 0) & (tok < self.vocab), tok, 0)
        buf.input_ids[:rows] = tok.reshape(-1).to(buf.input_ids.dtype)
        spec.hidden_states[:rows] = rep_(spec.hidden_states)
        for t in spec.block_tables.input_block_tables:
            t[:rows] = rep_(t)
        self.side_batch, self.side_ub = input_batch, input_batch.seq_lens_cpu_upper_bound
        input_batch.seq_lens_cpu_upper_bound = self.side_ub[:R].repeat_interleave(B)
        return rows

    # ---------------------------------------------------------------------------------------------- dynamic tree
    DEPTH_EPS = 1e-5  # per-depth score penalty: a child strictly below its parent even when lp == 0

    def _logprobs_at(self, rows, step, K):
        """(token ids int64 [rows, K], draft log-probs fp32 [rows, K]) of pass `step` from the stats buffers;
        missing candidates / NaN (capture) -> id 0, log-prob -inf."""
        st = self.dstats
        ids = st["ids"][:rows, step, :K].long()
        val = st["val"][:rows, step, :K]
        p1 = st["p1"][:rows, step]
        lp = val - val[:, :1] + torch.log(p1)[:, None]
        bad = (ids < 0) | (ids >= self.vocab) | torch.isnan(lp)
        return torch.where(bad, 0, ids), torch.where(bad, float("-inf"), lp)

    def _dyn_expand(self, R):
        """Pass 0 (root row r) -> candidates 0..K-1 (node ids 1..K, parent root, depth 1); pass-1 rows = the B
        best of them. Returns the pass-1 input tokens [R, B]."""
        K, B = self.cfg.topk, self.cfg.beam
        tok, lp = self._logprobs_at(R, 0, K)
        score = lp - self.DEPTH_EPS
        self.cand_tok[:R, :K] = tok
        self.cand_par[:R, :K] = 0
        self.cand_score[:R, :K] = score
        self.cand_dep[:R, :K] = 1
        if B <= K:
            val, sel = torch.topk(score, B, dim=1)
        else:  # more rows than candidates: duplicate the best (their children get -inf below)
            val, sel = torch.topk(score, K, dim=1)
            val = torch.cat([val, torch.full((R, B - K), float("-inf"), device=val.device)], 1)
            sel = torch.cat([sel, sel[:, :1].expand(R, B - K)], 1)
        self.row_score[:R * B] = val.reshape(-1)
        self.row_node[:R * B] = (sel + 1).reshape(-1)
        return tok.gather(1, sel)

    def _dyn_decode(self, spec, num_rows, num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp,
                    cg_mode, N) -> None:
        """Passes 1..D-1 over R x B rows (captured as the draft decode graph for budget N), then the N best
        candidates -> sorted-by-depth tree (tokens, parent indices, depths, ancestor bitmasks) in the sel_* buffers."""
        B = self.cfg.beam
        self.draft_group = B
        try:
            self._dyn_loop(spec, num_rows, num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp,
                           cg_mode, N)
        finally:
            self.draft_group = 0

    def _dyn_loop(self, spec, num_rows, num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp,
                  cg_mode, N) -> None:
        D, B, K = self.cfg.depth_of(N), self.cfg.beam, self.cfg.topk
        idx_mapping = spec.idx_mapping[:num_rows]
        positions = spec.input_buffers.positions[:num_rows]
        query_start_loc = spec.input_buffers.query_start_loc[: num_rows + 1]
        R = min(num_rows // B, self.max_tree_reqs, self.dstats["ids"].shape[0] // B)
        for step in range(1, D):
            if attn_metadata is not None and step == 1:
                spec.block_tables.compute_slot_mappings(idx_mapping, query_start_loc, positions, num_tokens_padded)
                spec._update_draft_decode_metadata(attn_metadata, num_rows)
            spec.current_draft_step.fill_(step)
            spec._prepare_eplb_forward(num_rows)
            last_h, h = spec._run_model(num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp,
                                        cg_mode)
            spec.sample_draft(last_h[:num_rows], spec.sample_src_positions[:num_rows], idx_mapping,
                              spec.temperature, spec.seeds, spec.current_draft_step, spec.draft_logits)
            if R == 0:
                continue
            tok, lp = self._logprobs_at(R * B, step, K)
            score = (self.row_score[:R * B, None] + lp - self.DEPTH_EPS).view(R, B * K)
            o = K + (step - 1) * B * K
            self.cand_tok[:R, o:o + B * K] = tok.view(R, B * K)
            self.cand_par[:R, o:o + B * K] = self.row_node[:R * B, None].expand(R * B, K).reshape(R, B * K)
            self.cand_score[:R, o:o + B * K] = score
            self.cand_dep[:R, o:o + B * K] = step + 1
            if step == D - 1:
                continue
            val, sel = torch.topk(score, B, dim=1)                      # next frontier rows
            spec.input_buffers.input_ids[:R * B] = tok.view(R, B * K).gather(1, sel).reshape(-1).to(
                spec.input_buffers.input_ids.dtype)
            parent_row = torch.div(sel, K, rounding_mode="floor")
            hv = h[:R * B].view(R, B, h.shape[-1])
            spec.hidden_states[:R * B] = hv.gather(1, parent_row[:, :, None].expand(R, B, h.shape[-1])).reshape(
                R * B, -1)
            self.row_score[:R * B] = val.reshape(-1)
            self.row_node[:R * B] = (sel + o + 1).reshape(-1)
        if R:
            self._dyn_select(R, N)

    def _dyn_select(self, R, N) -> None:
        D = self.cfg.depth_of(N)
        C = self.cfg.cands_of(D)
        score = self.cand_score[:R, :C]
        vals, top = torch.topk(score, N, dim=1)                          # candidate indices (node id - 1)
        dep = self.cand_dep[:R, :C].gather(1, top)
        order = torch.argsort(dep * (2 * C) + top, dim=1)                # by depth, then candidate index
        if self.trace is not None:
            self.trace.select(vals, order, R, N)
        top = top.gather(1, order)
        dep = dep.gather(1, order)
        tok = self.cand_tok[:R, :C].gather(1, top)
        par_id = self.cand_par[:R, :C].gather(1, top)                    # 0 = root
        # sized for the deepest budget: while graphs are captured the frontier rows can hold its node ids
        pos_of = torch.zeros((R, self.cfg.cands + 1), dtype=torch.int64, device=score.device)
        pos_of.scatter_(1, top + 1, torch.arange(1, N + 1, device=score.device).expand(R, N))
        par = pos_of.gather(1, par_id)                                   # new parent index (root = 0)
        self.sel_tok[:R, :N] = torch.where((tok >= 0) & (tok < self.vocab), tok, 0)
        self.sel_par[:R, 0] = -1
        self.sel_par[:R, 1:N + 1] = par.to(torch.int32)
        self.sel_dep[:R, 0] = 0
        self.sel_dep[:R, 1:N + 1] = dep.to(torch.int32)
        own = self.own_bits[:N + 1]
        anc = own[None].expand(R, N + 1, MASK_WORDS).clone() * 0
        anc[:, 0] = own[0]
        idx = torch.cat([torch.zeros((R, 1), dtype=torch.int64, device=score.device), par], 1)
        depth = torch.cat([torch.zeros((R, 1), dtype=torch.int64, device=score.device), dep], 1)
        for d in range(1, D + 1):                                       # parents are final one level earlier
            cand = anc.gather(1, idx[:, :, None].expand(R, N + 1, MASK_WORDS)) | own[None]
            anc = torch.where((depth == d)[:, :, None], cand, anc)
        self.sel_anc[:R, :N + 1] = torch.where(anc >= 2 ** 31, anc - 2 ** 32, anc).to(torch.int32)

    def side_decode(self, spec, num_rows, num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp,
                    cg_mode, num_speculative_steps) -> None:
        """Replaces the fused draft decode loop for side-chain budgets (also what the draft decode graphs capture):
        passes 1..D-1 over num_rows = R x B rows; after pass j the next inputs are row 0 <- (top-1, own hidden),
        the rows starting side chains at pass j + 1 (side_row(j + 1, rho)) <- (chain row's rank-(rho + 1)
        candidate, chain row's hidden), other rows <- (own top-1, own hidden). Candidates land in the draft-head
        stats buffers [row, pass, rank]."""
        if self.cfg.dyn:
            return self._dyn_decode(spec, num_rows, num_tokens_padded, attn_metadata, slot_mappings,
                                    num_tokens_across_dp, cg_mode, num_speculative_steps)
        self.draft_group = self.cfg.rows_per_req
        try:
            self._side_loop(spec, num_rows, num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp,
                            cg_mode)
        finally:
            self.draft_group = 0

    def _side_loop(self, spec, num_rows, num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp,
                   cg_mode) -> None:
        D, L, B = self.cfg.depth, self.cfg.side, self.cfg.rows_per_req
        idx_mapping = spec.idx_mapping[:num_rows]
        positions = spec.input_buffers.positions[:num_rows]
        query_start_loc = spec.input_buffers.query_start_loc[: num_rows + 1]
        # Only real side-chain batches (<= max tree requests) need transitions; capture also runs this with up to
        # 512 dummy rows, beyond the stats buffer.
        R = min(num_rows // B, self.max_tree_reqs, self.dstats["ids"].shape[0] // B)
        ids = self.dstats["ids"]
        for step in range(1, D):
            if attn_metadata is not None and step == 1:
                spec.block_tables.compute_slot_mappings(idx_mapping, query_start_loc, positions, num_tokens_padded)
                spec._update_draft_decode_metadata(attn_metadata, num_rows)
            spec.current_draft_step.fill_(step)
            spec._prepare_eplb_forward(num_rows)
            last_h, h = spec._run_model(num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp,
                                        cg_mode)
            spec.sample_draft(last_h[:num_rows], spec.sample_src_positions[:num_rows], idx_mapping,
                              spec.temperature, spec.seeds, spec.current_draft_step, spec.draft_logits)
            if step == D - 1 or R == 0:
                continue
            S = self.cfg.sibs
            top = ids[:R * B, step, :S + 1].view(R, B, S + 1)
            tok = top[:, :, 0].clone()
            starts = [side_row(step + 1, rho, L) for rho in range(1, S + 1)]  # side chains of origin step + 1
            for rho, bs in enumerate(starts, start=1):
                tok[:, bs] = top[:, 0, rho]
            # every id that reaches the draft embedding must be valid: -1 (no candidate, e.g. untouched stats rows
            # during capture / warmup) -> the row-0 top-1, and failing that token 0
            tok = torch.where(tok >= 0, tok, top[:, :1, 0].expand(R, B))
            tok = torch.where((tok >= 0) & (tok < self.vocab), tok, 0)
            spec.input_buffers.input_ids[:R * B] = tok.reshape(-1).to(spec.input_buffers.input_ids.dtype)
            hv = h[:R * B].view(R, B, h.shape[-1])
            nh = hv.clone()
            for bs in starts:
                nh[:, bs] = hv[:, 0]
            spec.hidden_states[:R * B] = nh.reshape(R * B, -1)

    def side_restore(self, spec, num_reqs):
        """End of propose: assemble the N node tokens per request from the stats buffers (pass 0 at row r, pass
        j >= 1 at row r * B + b) into draft_tokens[:R, :N]; restore the request count."""
        R = self.side_R
        if R is None:
            return num_reqs
        self.side_R = None
        N, B = self.propose_n, self.cfg.rows_per_req
        if self.cfg.dyn:
            spec.draft_tokens[:R, :N] = self.sel_tok[:R, :N]
            self.side_batch.seq_lens_cpu_upper_bound = self.side_ub
            self.side_batch = self.side_ub = None
            return R
        dev = spec.draft_tokens.device
        key = (N, str(dev))
        tab = self.side_idx.get(key)
        if tab is None:
            src = self.sources[N]
            tab = tuple(torch.tensor(x, dtype=torch.long, device=dev) for x in zip(*src))
            self.side_idx[key] = tab
        step, b, rank = tab
        r = torch.arange(R, device=dev)[:, None]
        row = torch.where(step[None, :] == 0, r, r * B + b[None, :])
        ids = self.dstats["ids"]
        tok = ids[row, step[None, :].expand_as(row), rank[None, :].expand_as(row)].to(spec.draft_tokens.dtype)
        top1 = ids[row, step[None, :].expand_as(row), 0].to(spec.draft_tokens.dtype)
        tok = torch.where(tok >= 0, tok, top1)  # missing candidate -> inert duplicate
        spec.draft_tokens[:R, :N] = torch.where((tok >= 0) & (tok < self.vocab), tok, 0)
        self.side_batch.seq_lens_cpu_upper_bound = self.side_ub
        self.side_batch = self.side_ub = None
        return R

    # ---------------------------------------------------------------------------------------------- dispatch
    def hook(self, event, *args):
        if event == "bind":
            return self.bind(*args)
        if not self.bound:
            if event == "side_expand":
                return args[2]  # num_reqs unchanged
            if event == "side_restore":
                return args[1]
            return None
        if event == "inputs":
            return self.inputs(*args)
        if event == "sample":
            return self.sample(*args)
        if event == "compact":
            return self.compact(*args)
        if event == "draft_steps":
            return self.draft_steps(*args)
        if event == "proposed":
            return self.proposed(*args)
        if event == "handler_count":
            return self.handler_count(*args)
        if event == "fix_prefill":
            return self.fix_prefill(*args)
        if event == "side_expand":
            return self.side_expand(*args)
        if event == "side_restore":
            return self.side_restore(*args)
        raise ValueError(f"{NAME}: unknown hook {event!r}")


_RT = []


def runtime() -> TreeRuntime:
    if not _RT:
        _RT.append(TreeRuntime())
    return _RT[0]


def hook(event, *args):
    return runtime().hook(event, *args)


def attn_plan(impl, layer, md):
    rt = runtime()
    return rt.attn_plan(impl, layer, md) if rt.bound else None


def attn_run(plan, impl, query, key_cache, value_cache, output, md) -> None:
    runtime().attn_run(plan, impl, query, key_cache, value_cache, output, md)


def prefill_last_row() -> bool:
    rt = runtime()
    return rt.bound and rt.prefill_last_row()


def is_side_budget(k) -> bool:
    rt = runtime()
    return rt.bound and rt.is_side_budget(k)


def side_decode(*args) -> None:
    runtime().side_decode(*args)
