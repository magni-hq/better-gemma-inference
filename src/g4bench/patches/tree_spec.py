"""Image patch ``tree_spec``: tree speculative decoding for Gemma 4 + MTP on vLLM v0.33.0 Model Runner V2 (greedy).

Milestone 1 (docs/tree_spec_design.md section 12): the draft's top-1 chain of depth D (12, unchanged draft passes)
plus, at every chain row, the draft's rank-2..k candidates as LEAF siblings (no extra draft rows: the candidates come
from the exact top-32 rescore the ``mtp_draft_head_q`` head already does). N = D * k draft nodes + the root.

Target: ``vllm/v1/worker/gpu/model_runner.py`` (v0.33.0, 2519 lines). This file is ALSO the shared runtime of the
companion patches ``tree_attn`` (triton_attn.py: tree-mask verify attention routing), ``tree_draft`` (target-dependent
AR speculator: draft first row from the accepted leaf) and ``tree_draft_graphs`` (draft decode CUDA graphs for depth
D): each patched file loads it by path (``/opt/g4patches/tree_spec.py``) under one module name, only when
``G4_TREE_BUDGETS`` is set. Unset: nothing is imported and every patched file behaves byte-for-byte as upstream.

Env:
  G4_TREE_BUDGETS   comma list of draft-node budgets N (each a multiple of D, 2 <= N / D <= 8, N + 1 <= 128). A
                    step whose scheduled draft count (vLLM's num_speculative_tokens_per_batch_size table) is one of
                    them proposes a tree with k = N / D leaves per chain row instead of an N-deep chain. Other
                    counts (the chain entries of the table) run upstream code.
  G4_TREE_DEPTH     D, the chain depth = draft passes per tree step (default 12).
  G4_TREE_ATTN_GLOBAL / G4_TREE_ATTN_SLIDING   verify-attention variant names (kernels/tree_verify_attn.py).
  G4_TREE_SPLITS_GLOBAL / G4_TREE_SPLITS_SLIDING   context split count ("auto" or an int; 1 = DIRECT).
  G4_TREE_MIN_SPLIT_TOKENS   minimum context tokens per split, applied on the device (default 128).
  G4_TREE_LOG_EVERY  tree steps between "g4bench tree_spec:" acceptance log lines (default 200; 0 = off).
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
PROPOSED_ADD = f"""\
            _g4_tree_hook("proposed", self, input_batch, draft_tokens, num_spec_tokens)  {MARKER}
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
            (PROPOSED_ANCHOR, PROPOSED_ADD + PROPOSED_ANCHOR))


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
        self.budgets = tuple(sorted({int(x) for x in raw.split(",") if x.strip()}))
        if not self.budgets:
            raise ValueError(f"{ENV} must list at least one draft-node budget")
        self.k = {}
        for n in self.budgets:
            if n % self.depth or not (2 <= n // self.depth <= 8) or n + 1 > MAX_NODES:
                raise ValueError(f"{ENV}: budget {n} must be D * k with D = {self.depth}, 2 <= k <= 8, N + 1 <= "
                                 f"{MAX_NODES}")
            self.k[n] = n // self.depth
        self.variant = {"global": env.get("G4_TREE_ATTN_GLOBAL", "").strip() or "g_m32_n32_d512",
                        "sliding": env.get("G4_TREE_ATTN_SLIDING", "").strip() or "s_m32_n32_d256"}
        self.splits = {"global": env.get("G4_TREE_SPLITS_GLOBAL", "").strip() or DEFAULT_SPLITS["global"],
                       "sliding": env.get("G4_TREE_SPLITS_SLIDING", "").strip() or DEFAULT_SPLITS["sliding"]}
        for kind, v in self.splits.items():
            if v != "auto" and int(v) < 1:
                raise ValueError(f"G4_TREE_SPLITS_{kind.upper()} must be 'auto' or >= 1")
        self.min_split_tokens = int(env.get("G4_TREE_MIN_SPLIT_TOKENS", "").strip() or 128)
        self.log_every = int(env.get("G4_TREE_LOG_EVERY", "").strip() or 200)


# ------------------------------------------------------------------------------------------------- tree shapes
def leaf_template(depth: int, k: int) -> list[int]:
    """Parents of the milestone-1 tree: root 0, chain 1..D (parent i - 1), then for chain depth d = 1..D the
    rank-2..k siblings of chain node d (parent d - 1), node index D + (d - 1) * (k - 1) + j + 1."""
    parent = [-1] + [i - 1 for i in range(1, depth + 1)]
    for d in range(1, depth + 1):
        parent += [d - 1] * (k - 1)
    return parent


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
        NUM_DV_BLOCKS: tl.constexpr, Q_IN_REGS: tl.constexpr,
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
}
MAX_SPLITS = 16
# Default context splits per layer type (G4_TREE_SPLITS_*). Milestone-1 profile (D-113): the old auto rule (programs
# >= 2 x SMs, up to 16 splits) plus a separate merge kernel cost 31 + 15 us per layer at 49 nodes; the Phase 1 bench
# (results/kernels/*tree_verify_attn_bench*) has sliding best at 4 splits and global improving up to ~8.
DEFAULT_SPLITS = {"global": "8", "sliding": "4"}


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
                          max_nodes, num_splits, var, ws, min_split_tokens):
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
        NUM_DV_BLOCKS=n_dv, Q_IN_REGS=bd == head_dim,
        num_warps=warps, num_stages=stages,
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


class TreeStep:
    __slots__ = ("n_tree", "pure", "max_nodes", "sample_tree")

    def __init__(self, n_tree: int, pure: bool, max_nodes: int, sample_tree: bool):
        self.n_tree, self.pure, self.max_nodes, self.sample_tree = n_tree, pure, max_nodes, sample_tree

    def __repr__(self):
        return (f"TreeStep(n_tree={self.n_tree}, pure={self.pure}, max_nodes={self.max_nodes}, "
                f"sample_tree={self.sample_tree})")


class TreeRuntime:
    def __init__(self, cfg: TreeConfig | None = None):
        self.cfg = cfg or TreeConfig()
        self.templates = {n: Shape(leaf_template(self.cfg.depth, k)) for n, k in self.cfg.k.items()}
        self.chain = Shape(chain_parents(MAX_NODES))
        self.budget_set = set(self.cfg.budgets)
        self.step = None            # None: capture / dummy (shape rule) | NOT_TREE | TreeStep
        self.n_draft = 0
        self.max_path = 2
        self.last = None            # (path, acc, ctx) of the step just verified with the tree sampler
        self.verified_tree = False
        self.propose_tree = False
        self.propose_n = 0
        self.bound = False
        self.compactor_cache = None
        self.counters = None
        self.tree_steps = 0
        self.checked: set = set()

    # ---------------------------------------------------------------------------------------------- bind
    def bind(self, runner) -> None:
        import numpy as np
        if os.environ.get("G4_DRAFT_PREFILL_LAST", "").strip() != "1":
            raise RuntimeError(f"{NAME}: {ENV} needs G4_DRAFT_PREFILL_LAST=1 (draft first row from the accepted leaf)")
        spec = runner.speculator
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
        if st is None or st["depth"] < self.cfg.depth or st["topn"] < kmax or st["rows"] < runner.max_num_reqs:
            st = dhq.enable_stats(spec.current_draft_step, int(runner.max_num_reqs), self.cfg.depth, 8)
        self.dstats = st
        dev = runner.device
        mt = int(runner.max_num_tokens)
        self.depth_b = torch.zeros(mt, dtype=torch.int32, device=dev)
        self.parent_b = torch.full((mt,), -1, dtype=torch.int32, device=dev)
        self.anc_b = torch.zeros((mt, MASK_WORDS), dtype=torch.int32, device=dev)
        self.delta_b = torch.zeros(mt, dtype=torch.int64, device=dev)
        self.width = steps + 1
        self.slot_kind = np.zeros(int(runner.max_num_reqs), dtype=np.int8)
        self.slot_n = np.zeros(int(runner.max_num_reqs), dtype=np.int32)
        self.sms = torch.cuda.get_device_properties(dev).multi_processor_count
        # Target attention shapes per layer type, read from the attention layers themselves (Gemma 4's HF config
        # makes head counts / head dims per-layer attributes; global config reads raise in transformers 5.x).
        self.shapes, H = layer_shapes(runner.compilation_config.static_forward_context)
        nmax = max(self.cfg.budgets) + 1
        self.ws = {}
        for kind, (kvh, hd, _) in self.shapes.items():
            var = self._variant(kind)
            H = self.shapes[kind][2]
            # the largest split count any tree batch size 1..max_tree_reqs bakes (graphs per batch size)
            s = max(self._splits(kind, r, n, H // kvh, kvh, hd, var, capacity_check=False)
                    for r in range(1, self.max_tree_reqs + 1) for n in range(2, nmax + 1))
            if s > 1:
                rp = rows_padded(nmax, H // kvh, var[0])
                bh = self.max_tree_reqs * kvh
                n_prog0 = _cdiv(nmax * (H // kvh), var[0]) * (hd // var[3])
                self.ws[kind] = ((torch.empty((bh, s + 1, rp, hd), dtype=torch.float32, device=dev),
                                  torch.empty((bh, s + 1, rp), dtype=torch.float32, device=dev),
                                  torch.empty((bh, s + 1, rp), dtype=torch.float32, device=dev),
                                  torch.zeros(bh * n_prog0, dtype=torch.int32, device=dev)), s, rp, bh)
        # host -> device staging for the per-step tree rows (pinned: the copy never blocks the host)
        self.stage_host = torch.zeros((mt, 3 + MASK_WORDS), dtype=torch.int32).pin_memory()
        self.stage_dev = torch.zeros((mt, 3 + MASK_WORDS), dtype=torch.int32, device=dev)
        self.rows_key = None
        self.counters = {"acc": torch.zeros((), dtype=torch.int64, device=dev),
                         "sib": torch.zeros((), dtype=torch.int64, device=dev),
                         "reqs": torch.zeros((), dtype=torch.int64, device=dev),
                         "hist": torch.zeros(self.width, dtype=torch.int64, device=dev)}
        self.bound = True
        logger.info("g4bench tree_spec: budgets %s (k %s, depth %d) at batch sizes <= %d; chain counts %s; attention "
                    "%s / %s, splits %s, min split tokens %d; workspace %s", self.cfg.budgets, self.cfg.k,
                    self.cfg.depth, self.max_tree_reqs, sorted(chain_ks), self.cfg.variant["global"],
                    self.cfg.variant["sliding"], self.cfg.splits, self.cfg.min_split_tokens,
                    {k: (v[1], v[2], v[3]) for k, v in self.ws.items()})

    def _variant(self, kind):
        name = self.cfg.variant[kind]
        if name not in VARIANTS or not name.startswith(kind[0] + "_"):
            raise ValueError(f"{NAME}: unknown {kind} variant {name!r}; known: {sorted(VARIANTS)}")
        return VARIANTS[name]

    def _splits(self, kind, R, max_nodes, group, kvh, hd, var, capacity_check=True):
        raw = self.cfg.splits[kind]
        s = int(raw) if raw != "auto" else auto_splits(R, kvh, max_nodes, group, hd, var, self.sms)
        if capacity_check and s > 1:
            w = self.ws.get(kind)
            if (w is None or s > w[1] or rows_padded(max_nodes, group, var[0]) > w[2] or R * kvh > w[3]):
                return 1
        return s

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
        key = (kinds.tobytes(), ns_.tobytes(), qlen.tobytes())
        rows = int(qlen.sum())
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

    # ---------------------------------------------------------------------------------------------- attention
    def attn_plan(self, impl, layer, md):
        if getattr(layer, "kv_sharing_target_layer_name", None):
            return None  # draft (Q-only, KV-shared) layers: never
        st = self.step
        if st is NOT_TREE:
            return None
        if st is None:  # CUDA-graph capture / warmup / dummy batches: shape rule
            mq = int(md.max_query_len)
            if mq - 1 not in self.budget_set:
                return None
            return TreeStep(n_tree=int(md.seq_lens.shape[0]), pure=True, max_nodes=mq, sample_tree=False)
        return st

    def attn_run(self, plan, impl, query, key_cache, value_cache, output, md) -> None:
        q = query if query.dim() == 3 else query.view(query.shape[0], -1, key_cache.shape[-1])
        out = output if output.dim() == 3 else output.view(output.shape[0], q.shape[1], q.shape[2])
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
        R = int(md.seq_lens.shape[0]) if plan.pure else plan.n_tree
        var = self._variant(kind)
        s = self._splits(kind, R, plan.max_nodes, group, kvh, head_dim, var)
        ws = self.ws[kind][0] if s > 1 else None
        tree_verify_attention(q, key_cache, value_cache, md.block_table[:R], md.seq_lens[:R],
                              md.query_start_loc[:R + 1], self.depth_b, self.anc_b, out, impl.scale, window,
                              plan.max_nodes, s, var, ws, self.cfg.min_split_tokens)

    # ---------------------------------------------------------------------------------------------- sampling
    def sample(self, runner, logits, input_batch, invalid_drafts):
        st = self.step
        if not isinstance(st, TreeStep) or not st.sample_tree:
            return None
        if invalid_drafts is not None:
            raise RuntimeError(f"{NAME}: structured-output requests in a tree step")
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
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled, input_batch.seq_lens, input_batch.cu_num_logits, input_batch.idx_mapping,
            runner.req_states.prefill_len.gpu)
        acc = torch.where(num_sampled > 0, acc, 0)  # non-final prefill chunks move nothing
        ctx = (input_batch.seq_lens[:R] - (cu_q[1:R + 1] - cu_q[:R])).to(torch.int32)
        self.last = (path, acc.to(torch.int32).contiguous(), ctx.contiguous())
        self.verified_tree = True
        self._count(path, acc)
        return SamplerOutput(sampled_token_ids=sampled, logprobs_tensors=None, num_nans=num_nans,
                             num_sampled=num_sampled, num_rejected=num_rejected)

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
                "tree_steps": self.tree_steps, "request_steps": reqs,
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
        elif np.any(ss.num_logprobs[idx] >= 0):
            why = "logprobs requested"
        elif getattr(input_batch, "has_structured_output_reqs", False):
            why = "structured output"
        if why is not None:
            _once(logging.WARNING, ("ineligible", why.split()[0]), "%s: tree budget %d but %s; upstream %d-deep chain "
                  "for such steps", NAME, int(num_spec), why, int(num_spec))
            return None
        self.propose_tree = True
        self.propose_n = int(num_spec)
        return self.cfg.depth

    def proposed(self, runner, input_batch, draft_tokens, num_spec) -> None:
        n = int(input_batch.num_reqs)
        idx = input_batch.idx_mapping_np[:n]
        if not self.propose_tree:
            self.slot_kind[idx] = 0
            return
        D, N = self.cfg.depth, self.propose_n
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
        return self.verified_tree

    # ---------------------------------------------------------------------------------------------- dispatch
    def hook(self, event, *args):
        if event == "bind":
            return self.bind(*args)
        if not self.bound:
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
        if event == "fix_prefill":
            return self.fix_prefill(*args)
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
