"""Kernel lab: packed-head split-K tree verify attention (kernels/tree_ctx_attn.py, "tva") vs the current Triton
tree kernel (kernels/tree_verify_attn.py) and vLLM's unified_attention.

Run on Modal inside the pinned vLLM image:
  g4bench modal script --path kernels/tree_ctx_attn_bench.py --execute [-- ARGS]
Writes $G4_OUT_DIR/tree_ctx_attn_bench.json; prints one JSON line per result.

Numerics (before timing; fp32 references of kernels/tree_verify_attn.py):
  tree   heterogeneous paged batch (contexts 517 / 1290 / 2100 so the window cuts in, 13 / 40 / 96-node trees,
         shuffled blocks), every tva variant x splits {1, 3, 8} (+ a repeat launch: counters reset, same output);
  chain  MASK 0 (causal chain, q_len 11, 3 requests incl. one with 0 rows) vs reference_causal_chain and vLLM.
Timing (cold: rotating KV sets, every call reads DRAM; CUDA graphs):
  tree   (layer, ctx, R, nodes): tva (variants x splits) vs the Triton tree kernel (its serving table variants x
         splits {4, 8, 16}, best taken);
  chain  (layer, ctx, R, q_len): tva MASK 0 vs vLLM unified_attention (3D split-K as the lead config bakes it for
         that size: global 3D iff R * q_len <= 192, sliding iff R * cdiv(q_len, 8) <= 8; else 2D).
Per-forward summary: 8 global + 40 sliding layers.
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
import tree_ctx_attn as TA  # noqa: E402
import tree_spec as TS  # noqa: E402
import tree_verify_attn as TV  # noqa: E402
from tree_verify_attn_bench import (LAYERS, Pool, make_vllm_call, time_calls, tree_inputs,  # noqa: E402
                                    vllm_scratch, vllm_segments)

T0 = time.time()
SCALE = 1.0
TOL = 3e-2
OLD_VARIANTS = {"global": ["g_m16_n32_d512", "g_m32_n32_d512"], "sliding": ["s_m16_n32_d256", "s_m32_n32_d256"]}
SPLITK_T = {"global": 192, "sliding": 8}   # lead config G4_SPLITK_T_FULL / _SLIDING


def log(obj) -> None:
    print(json.dumps(obj), flush=True)


def cdiv(a, b):
    return -(-a // b)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ints = lambda s: [int(x) for x in s.split(",") if x]  # noqa: E731
    p.add_argument("--layers", default="global,sliding")
    p.add_argument("--ctx", type=ints, default=[1024, 4096, 8192])
    p.add_argument("--tree-reqs", type=ints, default=[1, 2, 4])
    p.add_argument("--nodes", type=ints, default=[25, 45, 65])
    p.add_argument("--chain", default="1x13,4x13,8x9,16x11,32x9,64x5",
                   help="chain cases RxQ (requests x q_len; the lead's per-batch-size draft counts + 1)")
    p.add_argument("--variants", default="", help="comma list of tva variants (default: all for the layer)")
    p.add_argument("--splits", type=ints, default=[], help="tva split counts (default: a rule-centred sweep)")
    p.add_argument("--min-split-tokens", type=int, default=128)
    p.add_argument("--block-size-global", type=int, default=64)
    p.add_argument("--block-size-sliding", type=int, default=16)
    p.add_argument("--cold-mb", type=int, default=512)
    p.add_argument("--max-pool-gb", type=float, default=20.0)
    p.add_argument("--skip-old", action="store_true")
    p.add_argument("--skip-vllm", action="store_true")
    p.add_argument("--skip-numerics", action="store_true")
    p.add_argument("--skip-tree", action="store_true")
    p.add_argument("--skip-chain", action="store_true")
    p.add_argument("--budget-s", type=float, default=900.0)
    return p.parse_args(argv)


def tva_variants(layer, args):
    pool = TA.GLOBAL_VARIANTS if layer == "global" else TA.SLIDING_VARIANTS
    names = [n for n in args.variants.split(",") if n in pool] if args.variants else list(pool)
    return [pool[n] for n in names]


def split_cands(R, KVH, n, G, v, span, sms, args):
    if args.splits:
        return sorted(set(args.splits))
    progs = R * KVH * cdiv(n * G, v.block_m)
    cap = max(1, span // max(args.min_split_tokens, v.block_n))
    out = {1}
    for k in (1, 2, 3):   # wave-filling counts (one CTA per SM for the big tiles)
        s = (k * sms) // max(progs, 1)
        if 1 <= s <= min(cap, 32):
            out.add(s)
    s = round(sms / max(progs, 1) / 2)
    if 1 <= s <= min(cap, 32):
        out.add(s)
    return sorted(out)


# ----------------------------------------------------------------------------------------------- numerics
def numerics(ua, layer, args, dev, sms):
    L = LAYERS[layer]
    H, KVH, D, W = L["heads"], L["kv_heads"], L["head_dim"], L["window"]
    G = H // KVH
    bs = args.block_size_global if layer == "global" else args.block_size_sliding
    trees = [TS.synthetic_tree(13, seed=1), TS.synthetic_tree(40, seed=2), TS.synthetic_tree(96, seed=3)]
    ctxs = [517, 1290, 2100]
    nblk = cdiv(max(c + t.n for c, t in zip(ctxs, trees)), bs)
    pool = Pool(3, nblk, KVH, D, bs, 1, dev, shuffle=True, seed=7)
    bt, q = tree_inputs(trees, ctxs, H, D, dev)
    ref = TV.reference_tree_attention(q, pool.k, pool.v, pool.bt[0], bt["seq_lens"], bt["cu_q"], bt["depth"],
                                      bt["anc"], SCALE, W)
    rows = []
    for v in tva_variants(layer, args):
        for ns in (1, 3, 8):
            row = {"check": "numerics_tree", "layer": layer, "impl": f"tva:{v.name}", "splits": ns}
            try:
                out = torch.full_like(q, float("nan"))
                ws = TA.alloc_workspace(3, KVH, ns, 96, G, D, v, dev)
                ms = args.min_split_tokens if ns == 8 else 0
                TA.tva_attention(q, pool.k, pool.v, pool.bt[0], bt["seq_lens"], bt["cu_q"], bt["depth"], bt["anc"],
                                 out, SCALE, W, 96, ns, v, ws, ms)
                torch.cuda.synchronize()
                if ws is not None:
                    row["counters_reset"] = bool((ws[3] == 0).all())
                    out2 = torch.full_like(q, float("nan"))
                    TA.tva_attention(q, pool.k, pool.v, pool.bt[0], bt["seq_lens"], bt["cu_q"], bt["depth"],
                                     bt["anc"], out2, SCALE, W, 96, ns, v, ws, ms)
                    torch.cuda.synchronize()
                    row["repeat_max_abs_diff"] = float((out2.float() - out.float()).abs().nan_to_num(nan=1e9).max())
                err = (out.float() - ref).abs()
                row["max_abs_vs_ref"] = float(err.nan_to_num(nan=1e9).max())
                row["nan_rows"] = int(torch.isnan(out).any(dim=(1, 2)).sum())
                row["ok"] = (row["max_abs_vs_ref"] < TOL and row["nan_rows"] == 0
                             and row.get("counters_reset", True) and row.get("repeat_max_abs_diff", 0.0) < TOL)
            except Exception as e:  # noqa: BLE001
                row["error"] = repr(e)[:600]
            rows.append(row)
            log(row)
    # causal chain (MASK 0): q_len 11 for requests 0 and 2, request 1 has no rows (CUDA-graph padding style)
    ql = 11
    cctx = [700, 0, 1500]
    R = 3
    nblk = cdiv(max(cctx) + ql, bs)
    pool = Pool(R, nblk, KVH, D, bs, 1, dev, shuffle=True, seed=11)
    cu = torch.tensor([0, ql, ql, 2 * ql], dtype=torch.int32, device=dev)
    sl = torch.tensor([cctx[0] + ql, 0, cctx[2] + ql], dtype=torch.int32, device=dev)
    q = (torch.randn(2 * ql, H, D, device=dev) * (2.0 / math.sqrt(D))).to(torch.bfloat16)
    # reference per non-empty request
    ref = torch.zeros(2 * ql, H, D, device=dev)
    for i, r_ in ((0, 0), (1, 2)):
        ref[i * ql:(i + 1) * ql] = TV.reference_causal_chain(q[i * ql:(i + 1) * ql], pool.k, pool.v,
                                                             pool.bt[0][r_:r_ + 1], sl[r_:r_ + 1], ql, SCALE, W)
    for v in tva_variants(layer, args):
        for ns in (1, 4):
            row = {"check": "numerics_chain", "layer": layer, "impl": f"tva:{v.name}", "splits": ns}
            try:
                out = torch.full_like(q, float("nan"))
                ws = TA.alloc_workspace(R, KVH, ns, ql, G, D, v, dev)
                TA.tva_attention(q, pool.k, pool.v, pool.bt[0], sl, cu, None, None, out, SCALE, W, ql, ns, v, ws, 64,
                                 mask=0)
                torch.cuda.synchronize()
                row["max_abs_vs_ref"] = float((out.float() - ref).abs().nan_to_num(nan=1e9).max())
                row["ok"] = row["max_abs_vs_ref"] < TOL
            except Exception as e:  # noqa: BLE001
                row["error"] = repr(e)[:600]
            rows.append(row)
            log(row)
    return rows


# ----------------------------------------------------------------------------------------------- timing
def cold_pool(layer, ctx, R, n, args, dev):
    L = LAYERS[layer]
    KVH, D, W = L["kv_heads"], L["head_dim"], L["window"]
    bs = args.block_size_global if layer == "global" else args.block_size_sliding
    span = min(ctx, W - 1) if W else ctx
    touched = R * (span + n) * KVH * D * 2 * 2
    nblk = cdiv(ctx + n, bs)
    inst_bytes = R * nblk * bs * KVH * 2 * D * 2
    sets = max(2, cdiv(args.cold_mb * 2**20, touched))
    sets = max(1, min(sets, int(args.max_pool_gb * 2**30 // inst_bytes), 256))
    n_cold = sets if sets >= 16 else sets * cdiv(16, sets)
    return Pool(R, nblk, KVH, D, bs, sets, dev), sets, n_cold, span, touched


def best_tva(layer, R, n, q, pool, sets, n_cold, md, out, span, args, dev, sms, mask):
    L = LAYERS[layer]
    H, KVH, D, W = L["heads"], L["kv_heads"], L["head_dim"], L["window"]
    G = H // KVH
    res = []
    for v in tva_variants(layer, args):
        if time.time() - T0 > args.budget_s:
            break
        tried = {}
        try:
            for ns in split_cands(R, KVH, n, G, v, span, sms, args):
                ws = TA.alloc_workspace(R, KVH, ns, n, G, D, v, dev)

                def mk(i, ns=ns, ws=ws, v=v):
                    tb = pool.bt[i % sets]
                    return lambda: TA.tva_attention(q, pool.k, pool.v, tb, md["seq_lens"], md["cu_q"], md["depth"],
                                                    md["anc"], out, SCALE, W, n, ns, v, ws, args.min_split_tokens,
                                                    mask=mask)
                tried[ns] = time_calls([mk(i) for i in range(n_cold)])[0]
            b = min(tried, key=tried.get)
            res.append({"impl": f"tva:{v.name}", "splits": b, "cold_us": round(tried[b], 2),
                        "splits_us": {str(k): round(t, 2) for k, t in tried.items()}})
        except Exception as e:  # noqa: BLE001
            res.append({"impl": f"tva:{v.name}", "error": repr(e)[:400]})
    return res


def best_old(layer, R, n, q, pool, sets, n_cold, md, out, args, dev):
    L = LAYERS[layer]
    H, KVH, D, W = L["heads"], L["kv_heads"], L["head_dim"], L["window"]
    G = H // KVH
    res = []
    for name in OLD_VARIANTS[layer]:
        v = (TV.GLOBAL_VARIANTS if layer == "global" else TV.SLIDING_VARIANTS)[name]
        tried = {}
        try:
            for ns in (4, 8, 16):
                ws = TV.alloc_workspace(R, KVH, ns, n, G, D, v, dev)

                def mk(i, ns=ns, ws=ws, v=v):
                    tb = pool.bt[i % sets]
                    return lambda: TV.tree_verify_attention(q, pool.k, pool.v, tb, md["seq_lens"], md["cu_q"],
                                                            md["depth"], md["anc"], out, SCALE, W, n, ns, v, ws, 64)
                tried[ns] = time_calls([mk(i) for i in range(n_cold)])[0]
            b = min(tried, key=tried.get)
            res.append({"impl": f"tree:{name}", "splits": b, "cold_us": round(tried[b], 2)})
        except Exception as e:  # noqa: BLE001
            res.append({"impl": f"tree:{name}", "error": repr(e)[:400]})
    return res


def summarize(base, res, flops):
    ok = [x for x in res if "cold_us" in x]
    for x in res:
        log({**base, **x})
    out = dict(base)
    for pre in ("tva:", "tree:", "vllm"):
        c = [x for x in ok if x["impl"].startswith(pre)]
        if c:
            b = min(c, key=lambda x: x["cold_us"])
            k = pre.rstrip(":")
            out[f"{k}_best"] = b["impl"] + (f"/S{b['splits']}" if "splits" in b else "")
            out[f"{k}_us"] = b["cold_us"]
            out[f"{k}_tflops"] = round(flops / (b["cold_us"] * 1e6), 1)
    return out


def run_tree(ua, layer, ctx, R, n, args, dev, sms):
    L = LAYERS[layer]
    H, D = L["heads"], L["head_dim"]
    pool, sets, n_cold, span, touched = cold_pool(layer, ctx, R, n, args, dev)
    trees = [TS.synthetic_tree(n, seed=17 + i) for i in range(R)]
    md, q = tree_inputs(trees, [ctx] * R, H, D, dev)
    out = torch.empty_like(q)
    base = {"case": "tree", "layer": layer, "ctx": ctx, "reqs": R, "nodes": n, "unique_kv_mb": round(touched / 1e6, 2)}
    flops = 4 * R * n * H * (span + n) * D
    res = best_tva(layer, R, n, q, pool, sets, n_cold, md, out, span, args, dev, sms, 1)
    if not args.skip_old:
        res += best_old(layer, R, n, q, pool, sets, n_cold, md, out, args, dev)
    del pool
    torch.cuda.empty_cache()
    return summarize(base, res, flops)


def run_chain(ua, layer, ctx, R, ql, args, dev, sms):
    L = LAYERS[layer]
    H, KVH, D, W = L["heads"], L["kv_heads"], L["head_dim"], L["window"]
    pool, sets, n_cold, span, touched = cold_pool(layer, ctx, R, ql, args, dev)
    cu = torch.arange(0, R + 1, dtype=torch.int32, device=dev) * ql
    sl = torch.full((R,), ctx + ql, dtype=torch.int32, device=dev)
    q = (torch.randn(R * ql, H, D, device=dev) * (2.0 / math.sqrt(D))).to(torch.bfloat16)
    out = torch.empty_like(q)
    md = {"seq_lens": sl, "cu_q": cu, "depth": None, "anc": None}
    base = {"case": "chain", "layer": layer, "ctx": ctx, "reqs": R, "q_len": ql,
            "unique_kv_mb": round(touched / 1e6, 2)}
    flops = 4 * R * ql * H * (span + ql) * D
    res = best_tva(layer, R, ql, q, pool, sets, n_cold, md, out, span, args, dev, sms, 0)
    if ua is not None and not args.skip_vllm:
        blk_q = 16 // (H // KVH) if layer == "global" else 8  # vLLM BLOCK_Q: 16 rows / heads per KV head
        blk_q = max(1, blk_q)
        three_d = R * cdiv(ql, blk_q) <= SPLITK_T[layer]
        kd = torch.ones(1, dtype=torch.float32, device=dev).expand(R, KVH)
        segs = vllm_segments(R, sms)
        scratch = vllm_scratch(R * ql, H, D, segs, dev) if three_d else None
        try:
            calls = [make_vllm_call(ua, q, pool.k, pool.v, pool.bt[i % sets], out, cu, sl, ctx + ql, ql, W, kd,
                                    scratch, segs) for i in range(n_cold)]
            res.append({"impl": "vllm_3d" if three_d else "vllm_2d", "cold_us": round(time_calls(calls)[0], 2)})
        except Exception as e:  # noqa: BLE001
            res.append({"impl": "vllm", "error": repr(e)[:400]})
    del pool
    torch.cuda.empty_cache()
    return summarize(base, res, flops)


def main(argv=None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    out_dir = os.environ.get("G4_OUT_DIR", ".")
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    sms = props.multi_processor_count
    info = {"gpu": props.name, "sm": f"{props.major}.{props.minor}", "sms": sms, "torch": torch.__version__,
            "args": vars(args), "gluon_err": TA.GLUON_ERROR}
    try:
        import triton
        info["triton"] = triton.__version__
    except Exception:  # noqa: BLE001
        pass
    torch.manual_seed(0)
    ua = None
    if not args.skip_vllm:
        try:
            from vllm.v1.attention.ops import triton_unified_attention as tua
            from vllm.v1.attention.ops.triton_unified_attention import unified_attention as ua
            tua.MAX_3D_QUERY_LEN = 16
        except Exception as e:  # noqa: BLE001
            info["vllm_import_error"] = repr(e)[:400]
    log(info)
    layers = [x for x in args.layers.split(",") if x in LAYERS]
    checks, summ = [], []
    if not args.skip_numerics:
        for layer in layers:
            try:
                checks += numerics(ua, layer, args, dev, sms)
            except Exception as e:  # noqa: BLE001
                checks.append({"check": "numerics", "layer": layer, "error": repr(e)[:600]})
                log(checks[-1])
    cases = []
    if not args.skip_tree:
        cases += [("tree", layer, ctx, R, n) for R in args.tree_reqs for ctx in sorted(args.ctx, reverse=True)
                  for n in args.nodes for layer in layers]
    if not args.skip_chain:
        rq = [tuple(int(y) for y in x.split("x")) for x in args.chain.split(",") if x]
        cases += [("chain", layer, ctx, R, ql) for R, ql in sorted(rq, reverse=True)
                  for ctx in sorted(args.ctx, reverse=True) for layer in layers]
    stopped = None
    for kind, layer, ctx, R, n in cases:
        if time.time() - T0 > args.budget_s:
            stopped = f"budget {args.budget_s}s before {kind}/{layer}/{ctx}/{R}/{n}"
            break
        try:
            fn = run_tree if kind == "tree" else run_chain
            s = fn(ua, layer, ctx, R, n, args, dev, sms)
        except Exception as e:  # noqa: BLE001
            s = {"case": kind, "layer": layer, "ctx": ctx, "reqs": R, "n": n, "error": repr(e)[:600]}
            torch.cuda.empty_cache()
        s["summary"] = True
        log(s)
        summ.append(s)
    # per forward (8 global + 40 sliding)
    fwd = []
    for kind, ctx, R, n in sorted({(s["case"], s["ctx"], s["reqs"], s.get("nodes", s.get("q_len"))) for s in summ
                                   if "error" not in s}):
        g = next((s for s in summ if s["case"] == kind and s["ctx"] == ctx and s["reqs"] == R
                  and s.get("nodes", s.get("q_len")) == n and s["layer"] == "global"), None)
        sl_ = next((s for s in summ if s["case"] == kind and s["ctx"] == ctx and s["reqs"] == R
                    and s.get("nodes", s.get("q_len")) == n and s["layer"] == "sliding"), None)
        if g is None or sl_ is None:
            continue
        e = {"case": kind, "ctx": ctx, "reqs": R, "n": n}
        for k in ("tva", "tree", "vllm"):
            if f"{k}_us" in g and f"{k}_us" in sl_:
                e[f"{k}_ms"] = round((8 * g[f"{k}_us"] + 40 * sl_[f"{k}_us"]) / 1000, 3)
        fwd.append(e)
    log({"per_forward": fwd})
    if stopped:
        log({"stopped_early": stopped})
    info["wall_s"] = round(time.time() - T0, 1)
    with open(os.path.join(out_dir, "tree_ctx_attn_bench.json"), "w") as f:
        json.dump({"info": info, "numerics": checks, "summary": summ, "per_forward": fwd, "stopped": stopped}, f,
                  indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
