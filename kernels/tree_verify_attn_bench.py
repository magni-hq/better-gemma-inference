"""Kernel lab: tree verify attention (kernels/tree_verify_attn.py) vs vLLM's unified_attention on the chain.

Run on Modal inside the pinned vLLM image:
  g4bench modal script --path kernels/tree_verify_attn_bench.py --execute [-- ARGS]
Writes $G4_OUT_DIR/tree_verify_attn_bench.json; prints one JSON line per result.

Cases: layer (global: head_dim 512, 16 q : 1 KV; sliding: head_dim 256, 16 q : 8 KV, window 1024) x context
(--ctx, committed tokens before the tree) x requests (--reqs) x tree nodes (--nodes, incl. the root; 13 = today's
depth-12 chain). Trees: kernels/tree_spec.synthetic_tree (chain-first: top-1 chain of 12, then rank-2 siblings with
side chains). Paged cache exactly as vLLM's Triton backend views it (NHD physical, K|V split views, block size 64
global / 16 sliding); `cold` timing cycles through enough KV sets (>= --cold-mb) that every call reads from DRAM.
Implementations per case:
  tree:<variant>   the tree kernel, every variant of the layer, split counts {rule/2, rule, 2 x rule} (1 = DIRECT).
  vllm_chain13_3d / _2d   unified_attention on the equivalent 13-token causal chain (the cost baseline; 3D with
                   MAX_3D_QUERY_LEN raised to 16 as G4_MAX_3D_QLEN=16 does in the lead config).
  vllm_causal_n    unified_attention 2D with q_len = nodes, causal (same row count, NOT the tree mask): how vLLM's
                   own kernel would price that many verify rows.
Numerics (before timing): a heterogeneous paged batch (3 requests, contexts 517 / 1290 / 2100 so the sliding window
cuts in, chain / 40-node / 96-node trees, shuffled cache blocks) vs the fp32 reference, every variant, DIRECT and
SPLIT; and the 13-node chain: tree kernel vs vLLM unified_attention vs the causal fp32 reference.
Per-forward summary: 8 global + 40 sliding layers, best tree config vs best vLLM chain-13 path.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tree_spec as TS  # noqa: E402
import tree_verify_attn as TV  # noqa: E402

T0 = time.time()
SCALE = 1.0
LAYERS = {
    "global": {"heads": 16, "kv_heads": 1, "head_dim": 512, "window": 0, "count": 8},
    "sliding": {"heads": 16, "kv_heads": 8, "head_dim": 256, "window": 1024, "count": 40},
}
NUM_PAR_SOFTMAX_SEGMENTS = 16
MODEL_KV_HEADS = 8
TOL = 3e-2


def log(obj) -> None:
    print(json.dumps(obj), flush=True)


def cdiv(a, b):
    return -(-a // b)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ints = lambda s: [int(x) for x in s.split(",") if x]  # noqa: E731
    p.add_argument("--layers", default="global,sliding")
    p.add_argument("--ctx", type=ints, default=[1024, 8192])
    p.add_argument("--reqs", type=ints, default=[1, 4])
    p.add_argument("--nodes", type=ints, default=[13, 32, 64, 96])
    p.add_argument("--variants", default="", help="comma list of tree variants (default: all for the layer)")
    p.add_argument("--no-split-sweep", action="store_true", help="time only the rule's split count")
    p.add_argument("--splits", type=ints, default=[], help="explicit split counts to time (overrides the rule sweep)")
    p.add_argument("--min-split-tokens", type=int, default=128,
                   help="device-side minimum context tokens per split (the engine's G4_TREE_MIN_SPLIT_TOKENS)")
    p.add_argument("--block-size-global", type=int, default=64)
    p.add_argument("--block-size-sliding", type=int, default=16)
    p.add_argument("--cold-mb", type=int, default=512)
    p.add_argument("--max-pool-gb", type=float, default=20.0)
    p.add_argument("--target-programs", type=int, default=0, help="split rule target (0 = 2 x SMs)")
    p.add_argument("--skip-vllm", action="store_true")
    p.add_argument("--skip-numerics", action="store_true")
    p.add_argument("--budget-s", type=float, default=420.0, help="stop starting new cases after this wall time")
    return p.parse_args(argv)


def time_calls(calls, min_ms: float = 25.0):
    """Mean microseconds per call over a CUDA graph of `calls` (eager loop if capture fails)."""
    for f in calls:
        f()
    torch.cuda.synchronize()
    mode, g = "graph", None
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for f in calls[:2]:
                f()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for f in calls:
                f()
        run = g.replay
    except Exception:  # noqa: BLE001
        mode, g = "eager", None
        torch.cuda.synchronize()

        def run():
            for f in calls:
                f()
    run()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    run()
    en.record()
    torch.cuda.synchronize()
    reps = max(3, min(200, int(min_ms / max(st.elapsed_time(en), 1e-3))))
    st.record()
    for _ in range(reps):
        run()
    en.record()
    torch.cuda.synchronize()
    us = st.elapsed_time(en) * 1000.0 / (reps * len(calls))
    del g
    return us, mode


class Pool:
    """`sets` x R requests in one paged K|V pool (NHD physical [blocks, block_size, kv_heads, 2*hd]); each request
    owns `nblk` blocks; set i uses its own block-table rows (optionally shuffled)."""

    def __init__(self, R, nblk, kvh, d, bs, sets, dev, shuffle=False, seed=0):
        nb = sets * R * nblk
        self.pool = torch.empty((nb, bs, kvh, 2 * d), dtype=torch.bfloat16, device=dev)
        self.pool.normal_()
        self.k, self.v = self.pool.split(d, dim=-1)
        ids = torch.arange(nb, dtype=torch.int32, device=dev)
        if shuffle:
            g = torch.Generator(device="cpu").manual_seed(seed)
            ids = ids[torch.randperm(nb, generator=g).to(dev)]
        self.bt = [ids[i * R * nblk:(i + 1) * R * nblk].view(R, nblk).contiguous() for i in range(sets)]


def tree_inputs(trees, ctxs, H, D, dev):
    bt = TS.batch_tensors(trees, ctxs, device=dev)
    rows = int(bt["cu_q"][-1])
    q = (torch.randn(rows, H, D, device=dev) * (2.0 / math.sqrt(D))).to(torch.bfloat16)
    return bt, q


def variants_for(layer, args):
    pool = TV.GLOBAL_VARIANTS if layer == "global" else TV.SLIDING_VARIANTS
    if args.variants:
        return [pool[n] for n in args.variants.split(",") if n in pool]
    return list(pool.values())


def vllm_scratch(rows, H, D, segs, dev):
    import triton
    dp = triton.next_power_of_2(D)
    return (torch.empty((rows, H, segs, dp), dtype=torch.float32, device=dev),
            torch.empty((rows, H, segs), dtype=torch.float32, device=dev),
            torch.empty((rows, H, segs), dtype=torch.float32, device=dev))


def vllm_segments(R, sms):
    max_seqs_64 = (sms - 1) // (NUM_PAR_SOFTMAX_SEGMENTS * MODEL_KV_HEADS)
    return 64 if R <= max_seqs_64 else NUM_PAR_SOFTMAX_SEGMENTS


def make_vllm_call(ua, q, kc, vc, bt, out, cu, sl, max_k, q_len, window, kd, scratch, segs):
    so, sm, se = scratch if scratch is not None else (None, None, None)

    def f():
        ua(q=q, k=kc, v=vc, out=out, cu_seqlens_q=cu, max_seqlen_q=q_len, seqused_k=sl, max_seqlen_k=max_k,
           softmax_scale=SCALE, causal=True, window_size=(window - 1, 0) if window else (-1, -1),
           block_table=bt, softcap=0, q_descale=None, k_descale=kd, v_descale=kd,
           seq_threshold_3D=(1 << 30) if scratch is not None else None,
           num_par_softmax_segments=segs if scratch is not None else None,
           softmax_segm_output=so, softmax_segm_max=sm, softmax_segm_expsum=se)
    return f


def make_tree_call(q, pool, inst, bt, out, scale, window, max_nodes, ns, v, ws, min_split=0):
    kc, vc, table = pool.k, pool.v, pool.bt[inst]

    def f():
        TV.tree_verify_attention(q, kc, vc, table, bt["seq_lens"], bt["cu_q"], bt["depth"], bt["anc"], out, scale,
                                 window, max_nodes, ns, v, ws, min_split)
    return f


# ----------------------------------------------------------------------------------------------- numerics
def numerics(ua, layer, args, dev, sms):
    L = LAYERS[layer]
    H, KVH, D, W = L["heads"], L["kv_heads"], L["head_dim"], L["window"]
    bs = args.block_size_global if layer == "global" else args.block_size_sliding
    trees = [TS.synthetic_tree(13, seed=1), TS.synthetic_tree(40, seed=2), TS.synthetic_tree(96, seed=3)]
    ctxs = [517, 1290, 2100]
    nblk = cdiv(max(c + t.n for c, t in zip(ctxs, trees)), bs)
    pool = Pool(3, nblk, KVH, D, bs, 1, dev, shuffle=True, seed=7)
    bt, q = tree_inputs(trees, ctxs, H, D, dev)
    ref = TV.reference_tree_attention(q, pool.k, pool.v, pool.bt[0], bt["seq_lens"], bt["cu_q"], bt["depth"],
                                      bt["anc"], SCALE, W)
    rows = []
    for v in variants_for(layer, args):
        for ns in (1, 3, 8):
            row = {"check": "numerics", "layer": layer, "impl": f"tree:{v.name}", "splits": ns}
            try:
                out = torch.full_like(q, float("nan"))
                ws = TV.alloc_workspace(3, KVH, ns, 96, H // KVH, D, v, dev)
                TV.tree_verify_attention(q, pool.k, pool.v, pool.bt[0], bt["seq_lens"], bt["cu_q"], bt["depth"],
                                         bt["anc"], out, SCALE, W, 96, ns, v, ws, args.min_split_tokens if ns > 3
                                         else 0)
                torch.cuda.synchronize()
                if ws is not None:  # SPLIT: the counters must be back at zero, so a second launch is exact too
                    row["counters_reset"] = bool((ws[3] == 0).all())
                    out2 = torch.full_like(q, float("nan"))
                    TV.tree_verify_attention(q, pool.k, pool.v, pool.bt[0], bt["seq_lens"], bt["cu_q"], bt["depth"],
                                             bt["anc"], out2, SCALE, W, 96, ns, v, ws,
                                             args.min_split_tokens if ns > 3 else 0)
                    torch.cuda.synchronize()
                    row["repeat_max_abs_diff"] = float((out2.float() - out.float()).abs().nan_to_num(nan=1e9).max())
                err = (out.float() - ref).abs()
                row["max_abs_vs_ref"] = float(err.nan_to_num(nan=1e9).max())
                row["nan_rows"] = int(torch.isnan(out).any(dim=(1, 2)).sum())
                row["ok"] = (row["max_abs_vs_ref"] < TOL and row["nan_rows"] == 0
                             and row.get("counters_reset", True) and row.get("repeat_max_abs_diff", 0.0) < TOL)
            except Exception as e:  # noqa: BLE001
                row["error"] = repr(e)[:400]
            rows.append(row)
            log(row)
    # context-only rows (draft passes routed through the kernel): 4 rows per request at position p = ctx - 1,
    # no tree keys -> each row = plain decode attention over [0, p] (window by position)
    dr_trees = [TS.Tree([0, 1, 2, 3], [-1, 0, 0, 0]) for _ in range(3)]
    b2, q2 = tree_inputs(dr_trees, ctxs, H, D, dev)
    b2["depth"].fill_(-1)
    b2["anc"].zero_()
    ref2 = TV.reference_tree_attention(q2, pool.k, pool.v, pool.bt[0], b2["seq_lens"], b2["cu_q"], b2["depth"],
                                       b2["anc"], SCALE, W)
    for v in variants_for(layer, args)[:2]:
        for ns in (1, 4):
            row = {"check": "numerics_context_only", "layer": layer, "impl": f"tree:{v.name}", "splits": ns}
            try:
                out = torch.full_like(q2, float("nan"))
                ws = TV.alloc_workspace(3, KVH, ns, 4, H // KVH, D, v, dev)
                TV.tree_verify_attention(q2, pool.k, pool.v, pool.bt[0], b2["seq_lens"], b2["cu_q"], b2["depth"],
                                         b2["anc"], out, SCALE, W, 4, ns, v, ws, 64, has_tree=False)
                torch.cuda.synchronize()
                row["max_abs_vs_ref"] = float((out.float() - ref2).abs().nan_to_num(nan=1e9).max())
                row["ok"] = row["max_abs_vs_ref"] < TOL
            except Exception as e:  # noqa: BLE001
                row["error"] = repr(e)[:400]
            rows.append(row)
            log(row)
    # chain: tree kernel vs vLLM vs causal reference
    R, ql = 2, 13
    chain = [TS.chain_tree(5, list(range(100, 112))) for _ in range(R)]
    cctx = [700, 1500]
    nblk = cdiv(max(cctx) + ql, bs)
    pool = Pool(R, nblk, KVH, D, bs, 1, dev, shuffle=True, seed=11)
    bt, q = tree_inputs(chain, cctx, H, D, dev)
    ref_c = TV.reference_causal_chain(q, pool.k, pool.v, pool.bt[0], bt["seq_lens"], ql, SCALE, W)
    outs = {}
    v0 = variants_for(layer, args)[0]
    out = torch.empty_like(q)
    TV.tree_verify_attention(q, pool.k, pool.v, pool.bt[0], bt["seq_lens"], bt["cu_q"], bt["depth"], bt["anc"], out,
                             SCALE, W, ql, 1, v0)
    torch.cuda.synchronize()
    outs["tree"] = out.float()
    if ua is not None:
        kd = torch.ones(1, dtype=torch.float32, device=dev).expand(R, KVH)
        for path in ("3d", "2d"):
            try:
                o = torch.empty_like(q)
                scratch = vllm_scratch(R * ql, H, D, vllm_segments(R, sms), dev) if path == "3d" else None
                make_vllm_call(ua, q, pool.k, pool.v, pool.bt[0], o, bt["cu_q"], bt["seq_lens"], max(cctx) + ql, ql,
                               W, kd, scratch, vllm_segments(R, sms))()
                torch.cuda.synchronize()
                outs[f"vllm_{path}"] = o.float()
            except Exception as e:  # noqa: BLE001
                log({"check": "chain", "layer": layer, "impl": f"vllm_{path}", "error": repr(e)[:400]})
    row = {"check": "chain13", "layer": layer, "variant": v0.name}
    for k, o in outs.items():
        row[f"{k}_vs_ref"] = float((o - ref_c).abs().max())
        if k != "tree":
            row[f"tree_vs_{k}"] = float((outs["tree"] - o).abs().max())
    row["ok"] = row["tree_vs_ref"] < TOL
    rows.append(row)
    log(row)
    return rows


# ----------------------------------------------------------------------------------------------- timing
def run_case(ua, layer, ctx, R, n, args, dev, sms, copy_gbs):
    L = LAYERS[layer]
    H, KVH, D, W = L["heads"], L["kv_heads"], L["head_dim"], L["window"]
    G = H // KVH
    bs = args.block_size_global if layer == "global" else args.block_size_sliding
    span = min(ctx, W - 1) if W else ctx  # context keys a root row needs
    touched = R * (span + n) * KVH * D * 2 * 2
    nblk = cdiv(ctx + max(n, 13), bs)
    inst_bytes = R * nblk * bs * KVH * 2 * D * 2
    sets = max(2, cdiv(args.cold_mb * 2**20, touched))
    sets = max(1, min(sets, int(args.max_pool_gb * 2**30 // inst_bytes), 256))
    n_cold = sets if sets >= 16 else sets * cdiv(16, sets)
    pool = Pool(R, nblk, KVH, D, bs, sets, dev)
    trees = [TS.synthetic_tree(n, seed=17 + i) for i in range(R)]
    bt, q = tree_inputs(trees, [ctx] * R, H, D, dev)
    base = {"layer": layer, "ctx": ctx, "reqs": R, "nodes": n, "unique_kv_mb": round(touched / 1e6, 3),
            "kv_floor_us": round(touched / (copy_gbs * 1e3), 3), "rotate_sets": sets}
    flops = 4 * R * n * H * (span + n) * D  # upper bound (dense over every needed key)
    rows = []

    def finish(row, hot, cold):
        row.update({"hot_us": round(hot[0], 3), "cold_us": round(cold[0], 3), "timing": cold[1],
                    "cold_vs_floor": round(cold[0] / base["kv_floor_us"], 2),
                    "cold_tflops_ub": round(flops / (cold[0] * 1e6), 1), "elapsed_s": round(time.time() - T0, 1)})

    target = args.target_programs or 2 * sms
    out = torch.empty_like(q)
    for v in variants_for(layer, args):
        if time.time() - T0 > args.budget_s:
            break
        row = {**base, "impl": f"tree:{v.name}"}
        try:
            n0 = TV.choose_num_splits(R, KVH, span, n, G, D, v, target)
            if args.splits:
                cands = sorted(set(args.splits))
            else:
                cands = [n0] if args.no_split_sweep else sorted({max(1, n0 // 2), n0, 2 * n0} | ({1} if n0 > 1 else set()))
            tried = {}
            for ns in cands:
                ws = TV.alloc_workspace(R, KVH, ns, n, G, D, v, dev)
                calls = [make_tree_call(q, pool, i % sets, bt, out, SCALE, W, n, ns, v, ws, args.min_split_tokens)
                         for i in range(n_cold)]
                tried[ns] = (time_calls(calls), ws)
            best = min(tried, key=lambda k: tried[k][0][0])
            hot = time_calls([make_tree_call(q, pool, 0, bt, out, SCALE, W, n, best, v, tried[best][1],
                                             args.min_split_tokens)] * 16)
            row.update({"splits": best, "splits_rule": n0,
                        "splits_cold_us": {str(k): round(t[0][0], 3) for k, t in tried.items()}})
            finish(row, hot, tried[best][0])
        except Exception as e:  # noqa: BLE001
            row["error"] = repr(e)[:400]
        rows.append(row)
        log(row)

    if ua is not None and not args.skip_vllm:
        kd = torch.ones(1, dtype=torch.float32, device=dev).expand(R, KVH)
        specs = []
        if (layer, ctx, R) not in CHAIN_DONE:  # the chain-13 baseline once per (layer, ctx, R)
            CHAIN_DONE.add((layer, ctx, R))
            specs += [("vllm_chain13_3d", 13, True), ("vllm_chain13_2d", 13, False)]
        if n > 16:
            specs.append(("vllm_causal_n", n, False))
        for name, ql, three_d in specs:
            row = {**base, "impl": name, "q_len": ql}
            try:
                cu = torch.arange(0, R + 1, dtype=torch.int32, device=dev) * ql
                sl = torch.full((R,), ctx + ql, dtype=torch.int32, device=dev)
                qv = (torch.randn(R * ql, H, D, device=dev) * (2.0 / math.sqrt(D))).to(torch.bfloat16)
                o = torch.empty_like(qv)
                segs = vllm_segments(R, sms)
                scratch = vllm_scratch(R * ql, H, D, segs, dev) if three_d else None
                if scratch is not None:
                    scratch[1].fill_(float("nan"))
                calls = [make_vllm_call(ua, qv, pool.k, pool.v, pool.bt[i % sets], o, cu, sl, ctx + ql, ql, W, kd,
                                        scratch, segs) for i in range(n_cold)]
                calls[0]()
                torch.cuda.synchronize()
                if scratch is not None:
                    row["path_verified"] = bool(not torch.isnan(scratch[1]).all())
                hot = time_calls([calls[0]] * 16)
                cold = time_calls(calls)
                finish(row, hot, cold)
            except Exception as e:  # noqa: BLE001
                row["error"] = repr(e)[:400]
            rows.append(row)
            log(row)
    del pool, q
    torch.cuda.empty_cache()
    return rows


ALL_ROWS: list = []
CHAIN_DONE: set = set()


def per_forward(rows, args):
    def best(layer, ctx, R, n, prefix):
        ts = [r["cold_us"] for r in rows if r.get("layer") == layer and r.get("ctx") == ctx and r.get("reqs") == R
              and r.get("nodes", 13) in (n,) and r.get("impl", "").startswith(prefix) and "cold_us" in r]
        return min(ts) if ts else None

    def chain(layer, ctx, R):
        ts = [r["cold_us"] for r in rows if r.get("layer") == layer and r.get("ctx") == ctx and r.get("reqs") == R
              and r.get("impl", "").startswith("vllm_chain13") and "cold_us" in r]
        return min(ts) if ts else None

    out = []
    for ctx in args.ctx:
        for R in args.reqs:
            for n in args.nodes:
                ent = {"ctx": ctx, "reqs": R, "nodes": n}
                tg, ts_ = best("global", ctx, R, n, "tree:"), best("sliding", ctx, R, n, "tree:")
                cg, cs = chain("global", ctx, R), chain("sliding", ctx, R)
                ng, ns_ = LAYERS["global"]["count"], LAYERS["sliding"]["count"]
                if tg is not None and ts_ is not None:
                    ent["tree_us"] = round(ng * tg + ns_ * ts_, 1)
                if cg is not None and cs is not None:
                    ent["vllm_chain13_us"] = round(ng * cg + ns_ * cs, 1)
                if "tree_us" in ent and "vllm_chain13_us" in ent:
                    ent["delta_us"] = round(ent["tree_us"] - ent["vllm_chain13_us"], 1)
                out.append(ent)
    return out


def main(argv=None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    out_dir = os.environ.get("G4_OUT_DIR", ".")
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    sms = props.multi_processor_count
    info = {"gpu": props.name, "sm": f"{props.major}.{props.minor}", "sms": sms, "torch": torch.__version__,
            "args": vars(args), "triton_err": TV.TRITON_ERR}
    try:
        import triton
        info["triton"] = triton.__version__
    except Exception:  # noqa: BLE001
        pass
    torch.manual_seed(0)
    buf = torch.empty(512 * 1024**2, device=dev, dtype=torch.uint8)
    dst = torch.empty_like(buf)
    for _ in range(3):
        dst.copy_(buf)
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(20):
        dst.copy_(buf)
    en.record()
    torch.cuda.synchronize()
    copy_gbs = 2 * buf.numel() * 20 / (st.elapsed_time(en) * 1e6)
    info["copy_bandwidth_gbs"] = round(copy_gbs, 1)
    del buf, dst
    ua = None
    if not args.skip_vllm:
        try:
            import vllm
            from vllm.v1.attention.ops import triton_unified_attention as tua
            from vllm.v1.attention.ops.triton_unified_attention import unified_attention as ua
            tua.MAX_3D_QUERY_LEN = 16  # as G4_MAX_3D_QLEN=16 (max3d_qlen patch, lead config)
            info["vllm"] = getattr(vllm, "__version__", "?")
        except Exception as e:  # noqa: BLE001
            info["vllm_import_error"] = repr(e)[:400]
    log(info)
    layers = [x for x in args.layers.split(",") if x in LAYERS]
    checks = []
    if not args.skip_numerics:
        for layer in layers:
            try:
                checks += numerics(ua, layer, args, dev, sms)
            except Exception as e:  # noqa: BLE001
                checks.append({"check": "numerics", "layer": layer, "error": repr(e)[:400]})
                log(checks[-1])
    stopped = None
    # most informative first: R = 1, then R = 4; within, the chain then growing trees
    for R in args.reqs:
        for ctx in args.ctx:
            for layer in layers:
                for n in args.nodes:
                    if time.time() - T0 > args.budget_s:
                        stopped = {"stopped_early": f"budget {args.budget_s}s before {layer}/{ctx}/{R}/{n}"}
                        break
                    try:
                        ALL_ROWS.extend(run_case(ua, layer, ctx, R, n, args, dev, sms, copy_gbs))
                    except Exception as e:  # noqa: BLE001
                        ALL_ROWS.append({"layer": layer, "ctx": ctx, "reqs": R, "nodes": n, "error": repr(e)[:400]})
                        log(ALL_ROWS[-1])
                        torch.cuda.empty_cache()
                if stopped:
                    break
            if stopped:
                break
        if stopped:
            break
    if stopped:
        log(stopped)
    summary = per_forward(ALL_ROWS, args)
    log({"per_forward": summary})
    info["wall_s"] = round(time.time() - T0, 1)
    with open(os.path.join(out_dir, "tree_verify_attn_bench.json"), "w") as f:
        json.dump({"info": info, "numerics": checks, "rows": ALL_ROWS, "per_forward": summary, "stopped": stopped},
                  f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
