"""Kernel lab: KV compaction after tree acceptance (kernels/tree_kv_compact.py) on Gemma 4 12B's 48 target layers.

Run on Modal inside the pinned vLLM image:
  g4bench modal script --path kernels/tree_kv_compact_bench.py --execute [-- ARGS]
Writes $G4_OUT_DIR/tree_kv_compact_bench.json; prints one JSON line per result.

Layout as vLLM allocates it: per layer a [num_blocks, kv_heads, block_size, 2 * head_dim] BF16 tensor (logical; NHD
physical by default), 40 sliding layers (8 KV heads x 256, block 16) in 5 KV-cache groups of 8 with their own
(shuffled) block tables, 8 global layers (1 KV head x 512, block 64) in 1 group. Paths: a accepted drafts of which
the last `moves` sit on a side branch (p_k = k before the divergence, then k + offset), i.e. `moves` token copies
per request per layer; moves = 0 is a chain-prefix acceptance (launch cost only).
Checks: one compaction vs the torch reference (bit-exact) incl. an overlapping path (0, 2, 3, ...), then CUDA-graph
timing of `--calls` back-to-back compactions (2 launches each).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tree_kv_compact as KC  # noqa: E402

T0 = time.time()


def log(obj):
    print(json.dumps(obj), flush=True)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ints = lambda s: [int(x) for x in s.split(",") if x]  # noqa: E731
    p.add_argument("--reqs", type=ints, default=[1, 4, 16])
    p.add_argument("--moves", type=ints, default=[0, 1, 4, 8, 12])
    p.add_argument("--accepted", type=int, default=12, help="accepted drafts a per request")
    p.add_argument("--ctx", type=int, default=512, help="committed tokens (compaction cost does not depend on it)")
    p.add_argument("--tree-nodes", type=int, default=96)
    p.add_argument("--layout", choices=["nhd", "hnd"], default="nhd")
    p.add_argument("--chunk", type=ints, default=[1024, 2048, 4096])
    p.add_argument("--warps", type=ints, default=[4, 8])
    p.add_argument("--calls", type=int, default=20)
    return p.parse_args(argv)


def make_caches(R, ctx, nodes, layout, dev, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    caches, groups, tables = [], [], []
    specs = [("sliding", 8, 256, 16)] * 40 + [("global", 1, 512, 64)] * 8
    toks = ctx + nodes
    group_of = {}
    for i, (kind, kvh, hd, bs) in enumerate(specs):
        gid = (i // 8) if kind == "sliding" else 5
        nblk = -(-toks // bs)
        nb = R * nblk + 3
        if layout == "nhd":
            kv = torch.empty((nb, bs, kvh, 2 * hd), dtype=torch.bfloat16, device=dev).transpose(1, 2)
        else:
            kv = torch.empty((nb, kvh, bs, 2 * hd), dtype=torch.bfloat16, device=dev)
        kv.normal_()
        caches.append(kv)
        groups.append(gid)
        if gid not in group_of:
            perm = torch.randperm(nb, generator=g)[: R * nblk].to(torch.int32).view(R, nblk)
            group_of[gid] = perm.to(dev).contiguous()
    tables = [group_of[i] for i in range(6)]
    return caches, groups, tables


def make_paths(R, a, moves, max_path, dev, nodes):
    path = torch.zeros((R, max_path), dtype=torch.int32)
    for r in range(R):
        div = a - moves + 1  # first moved depth
        off = 13 + r % 3     # side branch nodes live after the 12-node chain
        for k in range(1, a + 1):
            path[r, k] = k if k < div else min(k + off, nodes - 1 - (a - k))
    return path.to(dev), torch.full((R,), a, dtype=torch.int32, device=dev)


def check(dev, layout):
    R, ctx, nodes = 3, 300, 40
    caches, groups, tables = make_caches(R, ctx, nodes, layout, dev, seed=1)
    ref = [c.clone() for c in caches]
    path = torch.tensor([[0, 2, 3, 4, 0, 0], [0, 1, 2, 20, 21, 0], [0, 1, 2, 3, 4, 5]], dtype=torch.int32, device=dev)
    acc = torch.tensor([3, 4, 5], dtype=torch.int32, device=dev)
    ctxs = torch.tensor([ctx, ctx + 5, ctx + 17], dtype=torch.int32, device=dev)
    comp = KC.TreeKVCompactor(caches, groups, tables)
    comp(ctxs, path, acc)
    torch.cuda.synchronize()
    KC.compact_reference(ref, groups, tables, ctxs.cpu(), path.cpu(), acc.cpu())
    bad = sum(int(not torch.equal(a, b)) for a, b in zip(caches, ref))
    row = {"check": "compaction_vs_reference", "layout": layout, "layers_mismatched": bad, "ok": bad == 0,
           "classes": len(comp.classes)}
    log(row)
    return row


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    info = {"gpu": props.name, "sms": props.multi_processor_count, "torch": torch.__version__, "args": vars(args),
            "triton_err": KC.TRITON_ERR}
    log(info)
    checks = [check(dev, "nhd"), check(dev, "hnd")]
    rows = []
    max_path = 17
    for R in args.reqs:
        caches, groups, tables = make_caches(R, args.ctx, args.tree_nodes, args.layout, dev)
        for mv in args.moves:
            path, acc = make_paths(R, args.accepted, min(mv, args.accepted), max_path, dev, args.tree_nodes)
            ctxs = torch.full((R,), args.ctx, dtype=torch.int32, device=dev)
            nbytes = KC.moved_bytes(caches, path.cpu(), acc.cpu())
            for chunk in args.chunk:
                for warps in args.warps:
                    row = {"reqs": R, "moves": mv, "accepted": args.accepted, "chunk": chunk, "warps": warps,
                           "moved_mb": round(nbytes / 1e6, 3), "layout": args.layout}
                    try:
                        comp = KC.TreeKVCompactor(caches, groups, tables, chunk=chunk, num_warps=warps)
                        comp(ctxs, path, acc)
                        torch.cuda.synchronize()
                        s = torch.cuda.Stream()
                        s.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(s):
                            comp(ctxs, path, acc)
                        torch.cuda.current_stream().wait_stream(s)
                        gph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(gph):
                            for _ in range(args.calls):
                                comp(ctxs, path, acc)
                        gph.replay()
                        torch.cuda.synchronize()
                        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        st.record()
                        for _ in range(10):
                            gph.replay()
                        en.record()
                        torch.cuda.synchronize()
                        us = st.elapsed_time(en) * 1000.0 / (10 * args.calls)
                        row.update({"us": round(us, 3), "gbs": round(2 * nbytes / (us * 1e3), 1) if nbytes else None})
                        del gph
                    except Exception as e:  # noqa: BLE001
                        row["error"] = repr(e)[:400]
                    rows.append(row)
                    log(row)
        del caches
        torch.cuda.empty_cache()
    info["wall_s"] = round(time.time() - T0, 1)
    out_dir = os.environ.get("G4_OUT_DIR", ".")
    with open(os.path.join(out_dir, "tree_kv_compact_bench.json"), "w") as f:
        json.dump({"info": info, "checks": checks, "rows": rows}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
