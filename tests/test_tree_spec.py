"""Tree speculative decoding (kernels/tree_spec.py, tree_verify_attn.py, tree_kv_compact.py): CPU checks of the
tree representation, bitmask, builders, greedy acceptance (incl. exact equivalence with plain greedy decoding),
compaction index math and in-place safety, the reference tree attention vs an independent per-node loop and vs the
causal chain, the kernels' split math, and that each Triton launch passes exactly the kernel's parameters (AST; no
Triton needed)."""
import ast
import importlib.util
import random
import sys

import pytest

from g4bench.paths import REPO

torch = pytest.importorskip("torch")

KDIR = REPO / "kernels"


def _load(name, fname):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, KDIR / fname)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


TS = _load("tree_spec", "tree_spec.py")   # the attention module imports it by this name in the bench
TV = _load("g4_tree_verify_attn", "tree_verify_attn.py")
KC = _load("g4_tree_kv_compact", "tree_kv_compact.py")


def random_tree(rnd, n, vocab=6):
    """Random topological tree with distinct sibling tokens (small vocab so matches are frequent)."""
    toks, parent = [rnd.randrange(vocab)], [-1]
    used = set()
    while len(toks) < n:
        p = rnd.randrange(len(toks))
        t = rnd.randrange(vocab)
        if (p, t) in used:
            continue
        used.add((p, t))
        toks.append(t)
        parent.append(p)
    return TS.Tree(toks, parent)


# ------------------------------------------------------------------------------------------------ representation
def test_tree_validation_rejects_bad_trees():
    with pytest.raises(ValueError):
        TS.Tree([1, 2], [0, 0])            # root must have parent -1
    with pytest.raises(ValueError):
        TS.Tree([1, 2, 3], [-1, 2, 0])     # parent after child
    with pytest.raises(ValueError):
        TS.Tree([1, 5, 5], [-1, 0, 0])     # duplicate sibling token
    with pytest.raises(ValueError):
        TS.Tree(list(range(129)), [-1] + list(range(128)))  # > 128 nodes
    t = TS.Tree([1, 5, 5], [-1, 0, 1])     # same token under different parents is fine
    assert t.depth == [0, 1, 2]


def test_chain_tree_and_layout():
    t = TS.chain_tree(9, [4, 5, 6])
    assert t.parent == [-1, 0, 1, 2] and t.depth == [0, 1, 2, 3]
    assert t.ancestors(3) == [0, 1, 2, 3] and t.path_tokens(3) == [4, 5, 6]
    lay = TS.verify_layout(t, 100)
    assert lay["slot_index"] == [100, 101, 102, 103] and lay["position"] == [100, 101, 102, 103]
    t2 = TS.Tree([9, 4, 7, 5], [-1, 0, 0, 1])
    lay2 = TS.verify_layout(t2, 50)
    assert lay2["slot_index"] == [50, 51, 52, 53]          # slots by node index
    assert lay2["position"] == [50, 51, 51, 52]            # RoPE / window by depth
    assert lay2["seq_len"] == 54


def test_ancestor_mask_words_bits_and_int32():
    rnd = random.Random(3)
    t = random_tree(rnd, 128, vocab=200)
    words = TS.ancestor_mask_words(t)
    assert len(words) == 128 and all(len(w) == 4 for w in words)
    for i in range(t.n):
        assert all(-(1 << 31) <= x < (1 << 31) for x in words[i])
        anc = set(t.ancestors(i))
        for k in range(t.n):
            assert TS.mask_bit(words[i], k) == (k in anc)
    # bit 31 (sign bit) round-trips
    chain = TS.chain_tree(0, list(range(1, 40)))
    w = TS.ancestor_mask_words(chain)
    assert TS.mask_bit(w[31], 31) and w[31][0] < 0 and w[39][1] == (1 << 8) - 1


# ------------------------------------------------------------------------------------------------ builders
def test_static_template_shape():
    tm = TS.static_template(12, 3)
    assert len(tm) == 54                                   # chain 12 + 12 siblings + 30 side nodes (cut at depth 12)
    parent = [-1] + [p for p, _ in tm]
    assert tm[:12] == [(d - 1, 0) for d in range(1, 13)]   # chain-first
    for i in range(1, len(parent)):
        assert 0 <= parent[i] < i
    depth = [0] * len(parent)
    for i in range(1, len(parent)):
        depth[i] = depth[parent[i]] + 1
    assert max(depth) == 12
    sibs = [(i + 1) for i, (p, r) in enumerate(tm) if r == 1]
    assert len(sibs) == 12 and all(parent[s] <= 11 for s in sibs)  # rank-2 siblings hang off chain nodes 0..11
    assert len(TS.static_template(12, 6)) == 75
    assert len(TS.static_template(12, 3, max_nodes=32)) == 31


def fake_draft(seed, vocab=50):
    """Deterministic draft: a fixed pseudo-random distribution per path."""
    def topk(path):
        r = random.Random(hash((seed, tuple(path))) & 0xFFFFFFFF)
        toks = r.sample(range(vocab), 8)
        logits = sorted((r.gauss(0, 2) for _ in range(8)), reverse=True)
        import math
        lse = math.log(sum(math.exp(x) for x in logits))
        return [(t, x - lse) for t, x in zip(toks, logits)]
    return topk


def test_tree_from_template_and_eagle2_tree():
    draft = fake_draft(1)
    t = TS.tree_from_template(3, TS.static_template(12, 3), draft)
    assert t.n == 55
    for i in range(1, 13):                                  # chain = repeated top-1
        assert t.tokens[i] == draft(t.path_tokens(i - 1))[0][0]
    e = TS.eagle2_tree(3, draft, beam=4, topk=4, passes=10, budget=64)
    assert e.n == 64
    for i in range(1, e.n):
        assert e.score[i] <= e.score[e.parent[i]] + 1e-12   # ancestor-closed by score
    # chain-first: nodes 1..D are the best-child chain from the root
    v, i = 0, 1
    while True:
        kids = e.children(v)
        if not kids:
            break
        best = max(kids, key=lambda c: (e.score[c], -c))
        assert best == i
        v, i = best, i + 1


def test_reorder_chain_first_is_topological():
    rnd = random.Random(5)
    for _ in range(20):
        t = random_tree(rnd, rnd.randrange(2, 60), vocab=30)
        t.score = [0.0] + [-rnd.random() * 5 for _ in range(t.n - 1)]
        r, order = TS.reorder_chain_first(t)
        assert sorted(order) == list(range(t.n)) and order[0] == 0
        assert [t.tokens[o] for o in order] == r.tokens
        for i in range(1, r.n):
            assert r.parent[i] < i and order[r.parent[i]] == t.parent[order[i]]


# ------------------------------------------------------------------------------------------------ acceptance
def test_accept_greedy_hand_example():
    #        0(9)
    #      /      \
    #   1(4)      2(7)
    #   /           \
    # 3(5)          4(8)
    t = TS.Tree([9, 4, 7, 5, 8], [-1, 0, 0, 1, 2])
    path, out = TS.accept_greedy(t, [7, 0, 8, 0, 6])
    assert path == [0, 2, 4] and out == [7, 8, 6]
    path, out = TS.accept_greedy(t, [3, 0, 0, 0, 0])
    assert path == [0] and out == [3]
    st = TS.next_draft_state(t, [0, 2, 4], [7, 8, 6], 100)
    assert st["root_token"] == 6 and st["hidden_row"] == 4 and st["position"] == 102 and st["seq_len"] == 103
    # vLLM's post_update: num_computed += query_len - num_rejected
    assert st["num_rejected"] == 2 and t.n - st["num_rejected"] == st["num_sampled"] == 3


def test_accept_greedy_chain_matches_vllm_chain_rule():
    rnd = random.Random(7)
    for _ in range(200):
        drafts = [rnd.randrange(4) for _ in range(12)]
        argmax = [rnd.randrange(4) for _ in range(13)]
        path, out = TS.accept_greedy(TS.chain_tree(1, drafts), argmax)
        a = 0
        while a < 12 and drafts[a] == argmax[a]:
            a += 1
        assert len(path) - 1 == a and out == drafts[:a] + [argmax[a]]


def test_tree_spec_decoding_equals_greedy_decoding():
    """The invariant that keeps outputs identical to non-speculative greedy: run a toy deterministic 'target'
    (next token = f(prefix)) with tree speculation from an imperfect draft; the emitted stream must equal plain
    greedy decoding token for token."""
    def target_next(prefix):
        return (sum((i + 3) * x for i, x in enumerate(prefix[-6:])) * 2654435761 >> 7) % 7

    def draft_topk(prefix_fn):
        def topk(path):
            pre = prefix_fn() + path
            good = target_next(pre)
            r = random.Random(hash(tuple(pre)) & 0xFFFF)
            toks = [good] + [x for x in r.sample(range(7), 7) if x != good][:5]
            if r.random() < 0.35:                            # draft often wrong at rank 1
                toks[0], toks[1] = toks[1], toks[0]
            return [(t, -0.3 * k - r.random() * 0.1) for k, t in enumerate(toks)]
        return topk

    prompt = [1, 2, 3]
    greedy = list(prompt)
    while len(greedy) < 120:
        greedy.append(target_next(greedy))
    for builder in ("static", "eagle2"):
        seq = list(prompt)
        steps = 0
        while len(seq) < 120:
            root = seq[-1]
            committed = seq[:-1]
            topk = draft_topk(lambda: list(seq))
            if builder == "static":
                tree = TS.tree_from_template(root, TS.static_template(6, 2), topk)
            else:
                tree = TS.eagle2_tree(root, topk, beam=3, topk=3, passes=6, budget=40)
            argmax = [target_next(committed + [root] + tree.path_tokens(i)) for i in range(tree.n)]
            path, out = TS.accept_greedy(tree, argmax)
            seq += out
            steps += 1
        assert seq[:120] == greedy[:120], builder
        assert steps < 100  # it actually speculated


def test_accept_greedy_batched_matches_scalar():
    rnd = random.Random(11)
    R, T, D = 6, 40, 12
    trees = [random_tree(rnd, rnd.randrange(1, T + 1), vocab=3) for _ in range(R)]
    tokens = torch.zeros(R, T, dtype=torch.long)
    parent = torch.full((R, T), -2, dtype=torch.long)
    argmax = torch.zeros(R, T, dtype=torch.long)
    nn = torch.tensor([t.n for t in trees])
    want = []
    for r, t in enumerate(trees):
        tokens[r, :t.n] = torch.tensor(t.tokens)
        parent[r, :t.n] = torch.tensor(t.parent)
        am = [rnd.randrange(3) for _ in range(t.n)]
        argmax[r, :t.n] = torch.tensor(am)
        want.append(TS.accept_greedy(t, am))
    path, acc, emitted = TS.accept_greedy_batched(tokens, parent, nn, argmax, D)
    for r, (p, o) in enumerate(want):
        a = len(p) - 1
        assert int(acc[r]) == a
        assert path[r, :a + 1].tolist() == p and (path[r, a + 1:] == -1).all()
        assert emitted[r, :a + 1].tolist() == o and (emitted[r, a + 1:] == -1).all()


# ------------------------------------------------------------------------------------------------ compaction
def test_compaction_moves_and_safety():
    assert TS.compaction_moves([0, 1, 2, 3], 10) == []                   # chain prefix: no copies
    assert TS.compaction_moves([0, 2, 3], 10) == [(12, 11), (13, 12)]    # overlapping: 12 is read then written
    assert TS.compaction_moves([0, 1, 14, 20], 0) == [(14, 2), (20, 3)]
    TS.assert_compaction_safe([0, 2, 3, 9])
    with pytest.raises(AssertionError):
        TS.assert_compaction_safe([0, 3, 2])


def test_compact_in_place_equals_out_of_place_gather():
    rnd = random.Random(13)
    bs = 4
    for _ in range(50):
        t = random_tree(rnd, rnd.randrange(2, 40), vocab=3)
        argmax = [rnd.randrange(3) for _ in range(t.n)]
        path, _ = TS.accept_greedy(t, argmax)
        TS.assert_compaction_safe(path)
        ctx = rnd.randrange(0, 30)
        nblk = (ctx + t.n + bs - 1) // bs
        bt = torch.randperm(nblk + 5)[:nblk]
        cache = torch.randn(nblk + 5, bs, 2, 3)
        dense = torch.stack([cache[int(bt[j // bs]), j % bs] for j in range(ctx + t.n)])
        TS.compact_in_place_reference(cache, bt, ctx, path, bs)
        after = torch.stack([cache[int(bt[j // bs]), j % bs] for j in range(ctx + t.n)])
        assert torch.equal(after[:ctx], dense[:ctx])
        for k, p in enumerate(path):
            assert torch.equal(after[ctx + k], dense[ctx + p])


def test_compact_reference_multi_group_layers():
    """kernels/tree_kv_compact.compact_reference (the kernel's torch twin) on a hybrid layout: two layer classes
    with different block sizes / head shapes, three KV-cache groups, NHD and HND physical layouts."""
    rnd = random.Random(17)
    R, ctx = 2, [9, 21]
    nodes = 30
    specs = [(2, 4, 4), (2, 4, 4), (2, 4, 4), (1, 8, 16)]  # (kvh, head_dim, block_size)
    group = [0, 1, 1, 2]
    tables = []
    for g, (kvh, hd, bs) in zip(range(3), [specs[0], specs[1], specs[3]]):
        nblk = (max(ctx) + nodes + bs - 1) // bs
        tables.append(torch.randperm(R * nblk + 2)[:R * nblk].view(R, nblk).int())  # disjoint blocks per request
    caches = []
    for i, (kvh, hd, bs) in enumerate(specs):
        nb = R * 64
        phys = torch.randn(nb, bs, kvh, 2 * hd) if i % 2 == 0 else torch.randn(nb, kvh, bs, 2 * hd)
        caches.append(phys.transpose(1, 2) if i % 2 == 0 else phys)  # logical [nb, kvh, bs, 2hd]
    paths = [[0, 2, 3, 7], [0, 1, 5, 6]]
    path = torch.zeros(R, 6, dtype=torch.int32)
    for r, p in enumerate(paths):
        path[r, :len(p)] = torch.tensor(p)
    acc = torch.tensor([3, 3], dtype=torch.int32)
    before = [c.clone() for c in caches]
    KC.compact_reference(caches, group, tables, torch.tensor(ctx), path, acc)
    for li, (kv, kv0) in enumerate(zip(caches, before)):
        bs = kv.shape[2]
        bt = tables[group[li]]
        for r in range(R):
            def tok(c, j):
                return c.transpose(1, 2)[int(bt[r, j // bs]), j % bs]
            for k, p in enumerate(paths[r]):
                assert torch.equal(tok(kv, ctx[r] + k), tok(kv0, ctx[r] + p))
            for j in range(ctx[r]):
                assert torch.equal(tok(kv, j), tok(kv0, j))
    assert KC.moved_bytes(caches, path, acc) == 5 * sum(c.shape[1] * c.shape[3] * c.element_size() for c in caches)
    del rnd


# ------------------------------------------------------------------------------------------------ attention refs
def _paged_batch(rnd, trees, ctxs, H, KVH, D, bs, seed=0):
    g = torch.Generator().manual_seed(seed)
    R = len(trees)
    nblk = max((c + t.n + bs - 1) // bs for c, t in zip(ctxs, trees))
    nb = R * nblk + 3
    perm = torch.randperm(nb, generator=g)
    bt = perm[:R * nblk].view(R, nblk).int()
    pool = torch.randn(nb, bs, KVH, 2 * D, generator=g, dtype=torch.float64).float()
    kc, vc = pool.split(D, dim=-1)
    b = TS.batch_tensors(trees, ctxs)
    q = torch.randn(int(b["cu_q"][-1]), H, D, generator=g) * 0.5
    return q, kc, vc, bt, b


@pytest.mark.parametrize("H,KVH,D,window", [(4, 2, 16, 0), (4, 2, 16, 9), (4, 1, 32, 0), (2, 2, 8, 6)])
def test_reference_tree_attention_matches_naive_loop(H, KVH, D, window):
    rnd = random.Random(19 + H + window)
    trees = [random_tree(rnd, n, vocab=50) for n in (1, 5, 13)] + [TS.synthetic_tree(20, depth=5, seed=2)]
    ctxs = [3, 17, 11, 25]
    q, kc, vc, bt, b = _paged_batch(rnd, trees, ctxs, H, KVH, D, bs=4)
    ref = TV.reference_tree_attention(q, kc, vc, bt, b["seq_lens"], b["cu_q"], b["depth"], b["anc"], 0.7, window)
    naive = TV.naive_tree_attention(q, kc, vc, bt, b["seq_lens"], b["cu_q"], [t.parent for t in trees], 0.7, window)
    assert torch.allclose(ref.double(), naive, atol=1e-5, rtol=1e-5)


def test_reference_tree_attention_on_chain_equals_causal_verify():
    rnd = random.Random(23)
    q_len = 13
    trees = [TS.chain_tree(1, list(range(2, 14))) for _ in range(3)]
    ctxs = [40, 7, 100]
    for window in (0, 32):
        q, kc, vc, bt, b = _paged_batch(rnd, trees, ctxs, 4, 2, 16, bs=8, seed=window)
        tree = TV.reference_tree_attention(q, kc, vc, bt, b["seq_lens"], b["cu_q"], b["depth"], b["anc"], 1.0, window)
        chain = TV.reference_causal_chain(q, kc, vc, bt, b["seq_lens"], q_len, 1.0, window)
        assert torch.allclose(tree, chain, atol=1e-5)


def test_tree_mask_dense_is_context_window_plus_ancestors():
    t = TS.Tree([0, 1, 2, 3, 4], [-1, 0, 0, 1, 2])
    b = TS.batch_tensors([t], [6])
    m = TV.tree_mask_dense(6, b["depth"], b["anc"], window=4)
    # node 3 (depth 2, pos 8) sees context j with 8 - j < 4 -> j in 5..5 and tree nodes {0, 1, 3}
    assert m[3].tolist() == [False] * 5 + [True] + [True, True, False, True, False]
    # root (pos 6) sees context 3..5
    assert m[0, :6].tolist() == [False, False, False, True, True, True]


def test_tree_differs_from_naive_causal_where_branches_exist():
    """Sanity: a branching tree must NOT give the causal-by-index result (the mask matters)."""
    rnd = random.Random(29)
    t = TS.Tree([1, 2, 3, 4], [-1, 0, 0, 2])
    q, kc, vc, bt, b = _paged_batch(rnd, [t], [10], 2, 1, 8, bs=4)
    tree = TV.reference_tree_attention(q, kc, vc, bt, b["seq_lens"], b["cu_q"], b["depth"], b["anc"], 1.0, 0)
    chain = TV.reference_causal_chain(q, kc, vc, bt, b["seq_lens"], t.n, 1.0, 0)
    assert torch.allclose(tree[:2], chain[:2], atol=1e-6)        # root and node 1 see the same keys either way
    assert not torch.allclose(tree[2:], chain[2:], atol=1e-3)    # node 2 must not see node 1


# ------------------------------------------------------------------------------------------------ kernel host math
def test_split_ranges_cover_context_exactly():
    for ctx in (0, 1, 31, 32, 517, 1290, 8192):
        for window in (0, 1024):
            for dmin in (0, 3):
                for ns in (1, 2, 3, 8, 16):
                    rs = TV.split_ranges_py(ctx, dmin, window, ns, 32)
                    lo = max(ctx + dmin - window + 1, 0) if window else 0
                    covered = [j for a, b in rs for j in range(a, b)]
                    assert covered == list(range(lo, ctx)), (ctx, window, dmin, ns)
                    assert all(a % 32 == lo % 32 or a == ctx for a, _ in rs[1:])


def test_choose_num_splits_regimes():
    gv = TV.GLOBAL_VARIANTS[TV.DEFAULT_GLOBAL]
    sv = TV.SLIDING_VARIANTS[TV.DEFAULT_SLIDING]
    # chain at 8K, one request: many splits; a 96-node tree at 1K: DIRECT (partials would outweigh the KV)
    assert TV.choose_num_splits(1, 1, 8192, 13, 16, 512, gv, 376) >= 8
    assert TV.choose_num_splits(1, 1, 1024, 96, 16, 512, gv, 376) == 1
    assert TV.choose_num_splits(4, 8, 1023, 96, 2, 256, sv, 376) <= 2
    for n in (13, 32, 64, 96):
        s = TV.choose_num_splits(1, 8, 1023, n, 2, 256, sv, 376)
        assert s >= 1 and (s & (s - 1)) == 0
    assert TV.rows_padded(96, 16, gv) == 1536 and TV.rows_padded(13, 2, sv) == 32


def test_batch_tensors_layout():
    trees = [TS.chain_tree(1, [2, 3]), TS.Tree([5, 6, 7], [-1, 0, 0])]
    b = TS.batch_tensors(trees, [10, 20])
    assert b["cu_q"].tolist() == [0, 3, 6] and b["seq_lens"].tolist() == [13, 23]
    assert b["depth"].tolist() == [0, 1, 2, 0, 1, 1]
    assert b["positions"].tolist() == [10, 11, 12, 20, 21, 21]
    assert b["slot_index"].tolist() == [10, 11, 12, 20, 21, 22]
    assert b["anc"].shape == (6, 4) and b["anc"][5, 0].item() == 0b101 and b["max_nodes"] == 3


# ------------------------------------------------------------------------------------------------ launch signatures
def _kernel_params(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return [a.arg for a in node.args.args]
    raise AssertionError(f"{name} not found")


def _launches(tree, name):
    out = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == name):
            out.append(node)
    return out


@pytest.mark.parametrize("fname,kernels", [
    ("tree_verify_attn.py", ["_tree_attn_partial"]),
    ("tree_kv_compact.py", ["_tree_kv_compact"]),
])
def test_triton_launches_pass_exactly_the_kernel_parameters(fname, kernels):
    tree = ast.parse((KDIR / fname).read_text(encoding="utf-8"))
    for k in kernels:
        params = _kernel_params(tree, k)
        calls = _launches(tree, k)
        assert calls, k
        for c in calls:
            kw = [x.arg for x in c.keywords if x.arg not in ("num_warps", "num_stages")]
            assert len(c.args) + len(kw) == len(params), (k, len(c.args), kw)
            assert params[len(c.args):] == kw, (k, params[len(c.args):], kw)


def test_reference_context_only_rows_equal_decode_at_position_p():
    """Draft rows through the kernel (has_tree=False): T rows of a request with depth -1, no ancestor bits and
    seq_len = ctx + T attend exactly to [0, ctx) at position ctx - 1 (window by position) - plain decode."""
    rnd = random.Random(31)
    trees = [TS.Tree([0, 1, 2, 3], [-1, 0, 0, 0]) for _ in range(2)]
    for window in (0, 6):
        q, kc, vc, bt, b = _paged_batch(rnd, trees, [9, 20], 4, 2, 16, bs=4, seed=window + 3)
        b["depth"].fill_(-1)
        b["anc"].zero_()
        out = TV.reference_tree_attention(q, kc, vc, bt, b["seq_lens"], b["cu_q"], b["depth"], b["anc"], 1.0, window)
        for r, ctx in enumerate([9, 20]):
            k, v = TV.gather_request_kv(kc, vc, bt[r], ctx)
            keys = [j for j in range(ctx) if window == 0 or (ctx - 1) - j < window]
            for i in range(4):
                row = 4 * r + i
                for h in range(4):
                    kk, vv = k[keys, h // 2].float(), v[keys, h // 2].float()
                    p = torch.softmax(kk @ q[row, h].float(), dim=0)
                    assert torch.allclose(out[row, h], p @ vv, atol=1e-5)
