"""KV compaction after greedy tree acceptance (Triton), plus the torch reference.

After verify, request r's accepted path is p_0 = 0 < p_1 < ... < p_a (tree node indices; kernels/tree_spec.py).
Node i's K/V sits at token index ctx_r + i. The committed sequence must be contiguous for the next step (the draft
and the next verify address KV by token index), so for k = 1..a with p_k != k: copy token ctx + p_k -> ctx + k, in
EVERY target attention layer. Gemma 4 12B: 48 layers (num_kv_shared_layers = 0), 40 sliding (8 KV heads x 256) and
8 global (1 KV head x 512); vLLM's hybrid allocator gives each layer type its own block size (16 / 64 in our runs:
equal 128 KiB pages) and splits layers into KV-cache groups with their own block tables (e.g. 5 sliding groups of 8
+ 1 full group). Chain-first node order means a chain-prefix acceptance (the common case) has a = p_a and moves
nothing; a side-branch acceptance moves only the nodes after the divergence.

Cache tensors as vLLM allocates them per layer: logical [num_blocks, num_kv_heads, block_size, 2 * head_dim]
(K | V in the last dim, which is contiguous; block/head/slot strides arbitrary, e.g. NHD or HND physical). One copy
unit = all heads x 2 * head_dim elements of one token, so K and V move together.

Kernel `_tree_kv_compact`: grid (R, layers of one class, chunks of the token row). Layers of a class share shape,
strides, dtype and block size; their base pointers come from an int64 pointer table, their block tables from a
per-KV-cache-group pointer table (as vLLM's own _compute_slot_mappings_kernel does), so ONE launch covers every
layer of a class (2 launches per step for Gemma 4). Each program walks k = 1..MAX_PATH-1 in increasing order:
load source row chunk, barrier, store destination chunk. In-place safety: a destination ctx + k can only equal the
source of an EARLIER move m < k (p_m = k), which that program already read; it never equals a later source because
p_m >= m > k. Programs own disjoint (request, layer, column chunk) ranges, so there are no cross-program races.
CUDA-graph safety: fixed grid (max requests x layers x chunks), per-request acc_len / path / ctx read on device,
requests with acc_len 0 (or padding rows) exit; no host sync.
"""

from __future__ import annotations

from dataclasses import dataclass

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


@dataclass
class _Class:
    layers: list            # indices into the caller's layer list
    ptrs: "torch.Tensor"     # int64 [L]
    groups: "torch.Tensor"   # int32 [L]
    block_size: int
    kvh: int
    row: int
    elem_bytes: int
    strides: tuple           # (block, slot, head) in elements


class TreeKVCompactor:
    """Built once per engine (pointer tables are persistent, so launches are CUDA-graph capturable).

    kv_caches:   per layer, vLLM's cache tensor [num_blocks, num_kv_heads, block_size, 2 * head_dim] (logical).
    layer_group: per layer, its KV-cache group index into block_tables.
    block_tables: per KV-cache group, the persistent [max_reqs, max_blocks] int32 table in batch-row order (vLLM
                 MRv2: BlockTables.input_block_tables[g] after gather_block_tables).
    """

    def __init__(self, kv_caches, layer_group, block_tables, chunk: int = 1024, num_warps: int = 4):
        assert len(kv_caches) == len(layer_group)
        dev = kv_caches[0].device
        self.chunk, self.num_warps = chunk, num_warps
        self.bt_ptrs = torch.tensor([t.data_ptr() for t in block_tables], dtype=torch.int64, device=dev)
        self.bt_strides = torch.tensor([t.stride(0) for t in block_tables], dtype=torch.int64, device=dev)
        self._keep = list(block_tables)
        classes: dict = {}
        for i, (kv, g) in enumerate(zip(kv_caches, layer_group)):
            nb, kvh, bs, row = kv.shape
            assert kv.stride(3) == 1, "last dim (K|V) must be contiguous"
            key = (kvh, bs, row, kv.element_size(), kv.stride(0), kv.stride(2), kv.stride(1), str(kv.dtype))
            classes.setdefault(key, []).append((i, g))
        self.classes = []
        for (kvh, bs, row, eb, s_blk, s_slot, s_head, _), items in classes.items():
            self.classes.append(_Class(
                layers=[i for i, _ in items],
                ptrs=torch.tensor([kv_caches[i].data_ptr() for i, _ in items], dtype=torch.int64, device=dev),
                groups=torch.tensor([g for _, g in items], dtype=torch.int32, device=dev),
                block_size=bs, kvh=kvh, row=row, elem_bytes=eb, strides=(s_blk, s_slot, s_head)))

    def __call__(self, ctx, path, acc_len) -> None:
        """ctx [R] int32 (token index of the root), path [R, MAX_PATH] int32 (path[:, 0] = 0, entries past acc_len
        ignored), acc_len [R] int32 (accepted drafts a; 0 or padding rows = no-op). R = rows of the block tables
        in use (batch order)."""
        R, max_path = path.shape
        assert path.stride(1) == 1
        for c in self.classes:
            n_chunks = -(-c.kvh * c.row // self.chunk)
            _tree_kv_compact[(R, len(c.layers), n_chunks)](
                c.ptrs, c.groups, self.bt_ptrs, self.bt_strides, ctx, path, acc_len,
                path.stride(0), c.strides[0], c.strides[1], c.strides[2],
                BLOCK_SIZE=c.block_size, KVH=c.kvh, ROW=c.row, ELEM_BYTES=c.elem_bytes,
                MAX_PATH=max_path, CHUNK=self.chunk, num_warps=self.num_warps)


def compact_reference(kv_caches, layer_group, block_tables, ctx, path, acc_len) -> None:
    """In-place torch reference (any device): same moves, same order, per layer."""
    for kv, g in zip(kv_caches, layer_group):
        view = kv.transpose(1, 2)  # [num_blocks, block_size, kvh, row]
        bs = view.shape[1]
        bt = block_tables[g]
        for r in range(path.shape[0]):
            a = int(acc_len[r])
            c = int(ctx[r])
            for k in range(1, a + 1):
                p = int(path[r, k])
                if p == k:
                    continue
                s, d = c + p, c + k
                view[int(bt[r, d // bs]), d % bs] = view[int(bt[r, s // bs]), s % bs].clone()


def moved_bytes(kv_caches, path, acc_len) -> int:
    """Bytes read (= written) by one compaction."""
    per_tok = sum(kv.shape[1] * kv.shape[3] * kv.element_size() for kv in kv_caches)
    moves = 0
    for r in range(path.shape[0]):
        a = int(acc_len[r])
        moves += sum(1 for k in range(1, a + 1) if int(path[r, k]) != k)
    return moves * per_tok
