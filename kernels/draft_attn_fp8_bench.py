"""Kernel lab: kernels/draft_attn_fp8.py (split-K FP8-KV decode attention for the MTP draft) vs vLLM unified_attention.

Run on Modal inside the pinned vLLM image:
    g4bench modal script --path kernels/draft_attn_fp8_bench.py --execute [-- --batches 8,16,32,64 --ctxs 1024,8192]
Layers exactly as served (src/g4bench/patches/draft_kv_fp8.py shadows, shapes from the serving logs):
  sliding  target layer 46 shadow (num_blocks, 8, 16, 512) fp8: 8 KV heads, head_dim 256, block 16, window 1024
  full     target layer 47 shadow (num_blocks, 1, 64, 1024) fp8: 1 KV head, head_dim 512, block 64
16 draft query heads (q_proj 4096 / 8192 = 16 x 256 / 512), softmax scale 1, per-tensor K/V scale 1.
Pages are scattered (random permutation); sliding requests only own the pages of their window (older table entries
point at the null page 0, as vLLM's sliding-window manager leaves them).
Per (B, ctx, layer):
  numerics   max |err| of ours / vLLM 2D / vLLM 3D vs an fp32 reference on the dequantised cache, ours vs vLLM
  tuning     cold (L2 flushed by a 256 MB read before every call) us/call of each config, best kept
  standalone cold and hot (same call back to back) us/call: ours (best cold cfg), vLLM 2D, vLLM 3D
Per (B, ctx): one draft engine step as a CUDA graph (pattern of kernels/draft_attn_l2_bench.py): P passes x
[sliding, w, sliding, w, sliding, w, full, w, head] with weight-stream readers of the draft's byte sizes:
  served (vLLM: sliding 3D at <= 8 requests else 2D (G4_SPLITK_T_SLIDING 8), full 3D), alt (other sliding kernel),
  ours, ours_rev (every other sliding call walks the programs in reverse), and sliding-only graphs with 1, 2, 3
  sliding calls per pass (marginal us of the 1st / 2nd / 3rd sliding call of a pass) and full-only graphs.
Plus q_len 1..4 mixed numerics (dot path, both layers) and a reverse-order bitwise check.
Writes $G4_OUT_DIR/draft_attn_fp8_bench.json (rewritten after every shape).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import triton

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import draft_attn_fp8 as DA  # noqa: E402
from draft_attn_l2_bench import stream_call, time_graph  # noqa: E402

T0 = time.time()
LAYERS = {
    "sliding": dict(kvh=8, d=256, bs=16, window=1024, heads=16, qs=0.125),
    "full": dict(kvh=1, d=512, bs=64, window=0, heads=16, qs=0.09),
}
FP8 = torch.float8_e4m3fn
SMS = 188  # set from the device in main()


def log(obj) -> None:
    obj = {"t": round(time.time() - T0, 1), **obj}
    print(json.dumps(obj, default=str), flush=True)


def cdiv(a, b):
    return -(-a // b)


class Pool:
    """Paged FP8 cache in the shadow's layout + block table for B requests of the given seq_lens."""

    def __init__(self, layer, seqs, dev, seed=0):
        L = LAYERS[layer]
        bs, kvh, d, W = L["bs"], L["kvh"], L["d"], L["window"]
        g = torch.Generator(device="cpu").manual_seed(seed)
        B = len(seqs)
        nblk = cdiv(max(seqs), bs)
        need = []
        for s in seqs:
            first = max(0, (s - W - 8) // bs) if W else 0  # sliding: only window pages are live
            need.append((first, cdiv(s, bs)))
        n_pages = sum(b - a for a, b in need)
        perm = (torch.randperm(n_pages, generator=g) + 1).to(torch.int32)
        table = torch.zeros((B, nblk), dtype=torch.int32)
        i = 0
        for r, (a, b) in enumerate(need):
            table[r, a:b] = perm[i:i + b - a]
            i += b - a
        self.bt = table.to(dev)
        kv = torch.empty((n_pages + 1, kvh, bs, 2 * d), dtype=FP8, device=dev)
        flat = kv.view(-1)
        step = 1 << 26
        torch.manual_seed(seed)
        for o in range(0, flat.numel(), step):
            n = min(step, flat.numel() - o)
            flat[o:o + n] = torch.randn(n, device=dev, dtype=torch.bfloat16).to(FP8)
        self.kv = kv
        self.k, self.v = kv.transpose(1, 2).split(d, dim=-1)
        self.mb = kv.numel() / 2**20


def vllm_call(ua, mode, L, q, pool, out, cu, sl, max_k, ql, kd, use3d, scratch):
    W = L["window"]

    def f():
        kw = {}
        if use3d:
            so, sm, se = scratch
            kw = dict(seq_threshold_3D=1 << 30, num_par_softmax_segments=so.shape[2], softmax_segm_output=so,
                      softmax_segm_max=sm, softmax_segm_expsum=se)
        ua(q=q, k=pool.k, v=pool.v, out=out, cu_seqlens_q=cu, max_seqlen_q=ql, seqused_k=sl, max_seqlen_k=max_k,
           softmax_scale=1.0, causal=True, window_size=(W - 1, 0) if W else (-1, -1), block_table=pool.bt, softcap=0,
           q_descale=None, k_descale=kd, v_descale=kd, kv_quant_mode=mode, **kw)
    return f


def vllm_scratch(T, H, d, dev, segs=16):
    dp = triton.next_power_of_2(d)
    return (torch.empty((T, H, segs, dp), dtype=torch.float32, device=dev),
            torch.empty((T, H, segs), dtype=torch.float32, device=dev),
            torch.empty((T, H, segs), dtype=torch.float32, device=dev))


def ours_call(L, q, pool, out, cu, sl, ql, cfg, ws, reverse=False):
    def f():
        DA.draft_attention_fp8(q, pool.k, pool.v, out, pool.bt, sl, cu, ql, L["window"], 1.0, cfg, ws,
                               reverse=reverse)
    return f


def candidates(layer, ctx, B):
    L = LAYERS[layer]
    out = []
    # run 1 (results/kernels/20261126T022018Z-draft_attn_fp8_bench-0922ff, B=16): pair n32/w8 S=1 won the sliding
    # layer (n32/w4 spills), dot n32/w8 S=8 the full one (S >= 16 lost to the single-program merge tail)
    if layer == "sliding":
        # run 2 (...-3f6020): n64/w16 spills (>= 480 us), drop it
        for bn, w in ((16, 4), (32, 8), (32, 16)):
            for pf in (1, 2):
                for s in (1, 2, 4):
                    out.append(DA.DfaConfig("pair", bn, w, 1, s, prefetch=pf))
                for s in (2, 3, 4, 6, 8):
                    out.append(DA.DfaConfig("pair", bn, w, 1, s, prefetch=pf, merge="kernel"))
        out.append(DA.DfaConfig("dot", 32, 4, 3, 2))
    else:
        sp_last, sp_k = ((4, 8), (4, 8, 16)) if ctx <= 2048 else ((8,), (8, 16, 32))
        for bn in (32, 64):
            for w in (4, 8):
                for s in sp_last:
                    out.append(DA.DfaConfig("dot", bn, w, 2, s))
                for s in sp_k:
                    out.append(DA.DfaConfig("dot", bn, w, 2, s, merge="kernel"))
                # wave-fit split counts (programs ~= k x SMs, one resident program per SM)
                for kw in (1, 2, 3):
                    s = (SMS * kw) // (B * L["kvh"])
                    if s >= 2 and s not in sp_k:
                        out.append(DA.DfaConfig("dot", bn, w, 2, s, merge="kernel"))
    progs = lambda c: B * L["kvh"] * c.splits  # noqa: E731
    return [c for c in out if progs(c) <= 16384]


def seqs_for(B, ctx):
    return [ctx - (r * 37) % 61 for r in range(B)]


def err(a, b):
    return float((a.float() - b.float()).abs().max())


class Case:
    """One (layer, B, ctx, q_len) problem: pool, q, metadata, outputs, vLLM calls."""

    def __init__(self, ua, mode, layer, B, ctx, dev, qlens=None, seed=0):
        L = LAYERS[layer]
        self.L, self.layer, self.B, self.ctx = L, layer, B, ctx
        qlens = qlens or [1] * B
        self.ql = max(qlens)
        self.seqs = seqs_for(B, ctx)
        self.pool = Pool(layer, self.seqs, dev, seed)
        T = sum(qlens)
        torch.manual_seed(seed + 1)
        self.q = (torch.randn(T, L["heads"], L["d"], device=dev) * L["qs"]).to(torch.bfloat16)
        self.cu = torch.tensor([0] + list(torch.tensor(qlens).cumsum(0)), dtype=torch.int32, device=dev)
        self.sl = torch.tensor(self.seqs, dtype=torch.int32, device=dev)
        self.out = torch.empty_like(self.q)
        self.out2 = torch.empty_like(self.q)
        self.kd = torch.ones(1, dtype=torch.float32, device=dev).expand(B, L["kvh"])
        self.scratch = vllm_scratch(T, L["heads"], L["d"], dev)
        self.v2d = vllm_call(ua, mode, L, self.q, self.pool, self.out2, self.cu, self.sl, max(self.seqs), self.ql,
                             self.kd, False, None)
        self.v3d = vllm_call(ua, mode, L, self.q, self.pool, self.out2, self.cu, self.sl, max(self.seqs), self.ql,
                             self.kd, True, self.scratch)
        self._ref = None
        self.ws = {}

    def ref(self):
        if self._ref is None:
            self._ref = DA.reference_attention(self.q, self.pool.k, self.pool.v, self.pool.bt, self.sl, self.cu,
                                               self.L["window"], 1.0)
        return self._ref

    def workspace(self, cfg):
        key = (cfg.path, cfg.block_m, cfg.splits)
        if key not in self.ws:
            self.ws[key] = DA.alloc_workspace(self.B, self.L["kvh"], self.ql, self.L["heads"] // self.L["kvh"],
                                              self.L["d"], cfg, self.q.device)
        return self.ws[key]

    def ours(self, cfg, reverse=False, out=None):
        return ours_call(self.L, self.q, self.pool, self.out if out is None else out, self.cu, self.sl, self.ql, cfg,
                         self.workspace(cfg), reverse)

    def run_vllm(self, which):
        """(output clone, error string)."""
        try:
            self.out2.fill_(float("nan"))
            (self.v2d if which == "2d" else self.v3d)()
            torch.cuda.synchronize()
            return self.out2.clone(), None
        except Exception as e:  # noqa: BLE001
            return None, repr(e)[:200]


def cold_us(f, flush, flush_t, n=8, reps=5):
    t = time_graph([g for _ in range(n) for g in (flush, f)], reps=reps)
    return (t - flush_t) / n


def hot_us(f, n=20, reps=10):
    return time_graph([f] * n, reps=reps) / n


def tune(case, flush, flush_t, tol, budget_left):
    best, rows, failed = None, [], {}
    t_start = time.time()
    for cfg in candidates(case.layer, case.ctx, case.B):
        if time.time() - t_start > budget_left:
            break
        ck = (cfg.path, cfg.block_n, cfg.warps, cfg.stages, cfg.block_m, cfg.prefetch, cfg.merge)
        if ck in failed:
            continue
        try:
            case.out.fill_(float("nan"))
            case.ours(cfg)()
            torch.cuda.synchronize()
            e = err(case.out, case.ref())
            if not e <= tol:
                rows.append({"cfg": cfg.name, "err": e, "bad": True})
                continue
            us = cold_us(case.ours(cfg), flush, flush_t)
        except Exception as ex:  # noqa: BLE001
            failed[ck] = repr(ex)[:200]
            rows.append({"cfg": cfg.name, "error": failed[ck]})
            continue
        rows.append({"cfg": cfg.name, "cold_us": round(us, 2), "err": e})
        if best is None or us < best[1]:
            best = (cfg, us)
    return best, rows


def step_graph(P, attn, wl, wh, wout):
    """attn(p, li) -> call or None for li in 0..3 (3 sliding, 1 full)."""
    calls = []
    for p in range(P):
        for li in range(4):
            c = attn(p, li)
            if c is not None:
                calls.append(c)
            calls.append(stream_call(wl, wout, False))
        calls.append(stream_call(wh, wout, False))
    return calls


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="16,64,8,32")
    ap.add_argument("--ctxs", default="1024,8192")
    ap.add_argument("--passes", default="8:10,16:10,32:6,64:4", help="B:P (draft passes per engine step)")
    ap.add_argument("--head-mb", type=float, default=132.0)
    ap.add_argument("--tol", type=float, default=2e-2)
    ap.add_argument("--budget-s", type=float, default=600.0, help="stop starting new shapes after this")
    ap.add_argument("--tune-s", type=float, default=40.0, help="tuning time cap per (shape, layer)")
    ap.add_argument("--smoke", action="store_true", help="numerics + a few timings only")
    ap.add_argument("--no-step", action="store_true")
    a = ap.parse_args(argv)
    dev = torch.device("cuda")
    global SMS
    SMS = torch.cuda.get_device_properties(0).multi_processor_count
    out_dir = os.environ.get("G4_OUT_DIR", ".")
    res = {"gpu": torch.cuda.get_device_name(), "sms": torch.cuda.get_device_properties(0).multi_processor_count,
           "l2_mb": torch.cuda.get_device_properties(0).L2_cache_size / 2**20, "triton": triton.__version__,
           "torch": torch.__version__, "args": vars(a), "numerics_qlen": [], "shapes": [], "steps": []}

    def dump():
        json.dump(res, open(os.path.join(out_dir, "draft_attn_fp8_bench.json"), "w"), indent=1)

    from vllm.v1.attention.ops import triton_unified_attention as tua
    ua = tua.unified_attention
    mode = tua.KVQuantMode.FP8_PER_TENSOR
    log({k: res[k] for k in ("gpu", "sms", "l2_mb", "triton", "torch")})

    # ---- q_len 1..4 mixed numerics (dot path) + reverse bitwise check
    for layer in ("sliding", "full"):
        try:
            qlens = [1 + (r % 4) for r in range(16)]
            c = Case(ua, mode, layer, 16, 1024 + 300, dev, qlens=qlens, seed=5)
            row = {"layer": layer, "qlens": "1..4", "B": 16}
            for cfg in (DA.DfaConfig("dot", 32, 4, 2, 1), DA.DfaConfig("dot", 32, 4, 2, 4),
                        DA.DfaConfig("dot", 32, 4, 2, 4, block_m=32),
                        DA.DfaConfig("dot", 32, 4, 2, 8, block_m=32, merge="kernel")):
                try:
                    c.out.fill_(float("nan"))
                    c.ours(cfg)()
                    torch.cuda.synchronize()
                    o1 = c.out.clone()
                    c.ours(cfg, reverse=True)()
                    torch.cuda.synchronize()
                    row[cfg.name] = {"err_ref": err(o1, c.ref()), "rev_bitwise": bool(torch.equal(o1, c.out))}
                except Exception as ex:  # noqa: BLE001
                    row[cfg.name] = repr(ex)[:200]
            for which in ("2d", "3d"):
                o, e = c.run_vllm(which)
                row[f"vllm_{which}"] = e if o is None else {"err_ref": err(o, c.ref())}
            log({"numerics_qlen": row})
            res["numerics_qlen"].append(row)
            del c
        except Exception as ex:  # noqa: BLE001
            log({"numerics_qlen_error": layer, "e": repr(ex)[:300]})
    torch.cuda.empty_cache()
    dump()

    flush_buf = torch.randn(128 << 20, device=dev, dtype=torch.bfloat16)  # 256 MB = 2 x L2
    flush_out = torch.empty(1 << 16, device=dev, dtype=torch.float32)
    flush = stream_call(flush_buf, flush_out, False)
    flush_t = time_graph([flush] * 8, reps=5)
    res["flush_us"] = round(flush_t / 8, 1)
    passes = dict(tuple(map(int, x.split(":"))) for x in a.passes.split(","))

    for B in map(int, a.batches.split(",")):
        for ctx in map(int, a.ctxs.split(",")):
            if time.time() - T0 > a.budget_s:
                log({"skipped_budget": [B, ctx]})
                continue
            cases, best = {}, {}
            for layer in ("sliding", "full"):
                c = Case(ua, mode, layer, B, ctx, dev, seed=B + ctx)
                cases[layer] = c
                row = {"layer": layer, "B": B, "ctx": ctx, "kv_mb_read": None, "pool_mb": round(c.pool.mb, 1)}
                L = c.L
                n_tok = sum(min(s, L["window"]) if L["window"] else s for s in c.seqs)
                row["kv_mb_read"] = round(n_tok * L["kvh"] * 2 * L["d"] / 2**20, 1)
                b, trows = tune(c, flush, flush_t, a.tol, a.tune_s if not a.smoke else 10.0)
                row["tune"] = trows
                if b is None:
                    log({"no_valid_cfg": row})
                    res["shapes"].append(row)
                    continue
                cfg = b[0]
                best[layer] = cfg
                row["best"] = cfg.name
                c.out.fill_(float("nan"))
                c.ours(cfg)()
                torch.cuda.synchronize()
                ours_o = c.out.clone()
                row["ours_err_ref"] = err(ours_o, c.ref())
                c.ours(cfg, reverse=True)()
                torch.cuda.synchronize()
                row["ours_rev_bitwise"] = bool(torch.equal(ours_o, c.out))
                for which in ("2d", "3d"):
                    o, e = c.run_vllm(which)
                    if o is None:
                        row[f"vllm_{which}"] = {"error": e}
                        continue
                    f = c.v2d if which == "2d" else c.v3d
                    row[f"vllm_{which}"] = {"err_ref": err(o, c.ref()), "err_vs_ours": err(o, ours_o),
                                            "cold_us": round(cold_us(f, flush, flush_t), 2),
                                            "hot_us": round(hot_us(f), 2)}
                row["ours"] = {"cold_us": round(cold_us(c.ours(cfg), flush, flush_t), 2),
                               "hot_us": round(hot_us(c.ours(cfg)), 2)}
                # best hot cfg among the 6 best cold ones (2nd / 3rd sliding calls of a pass run L2-hot at B <= 16)
                ok_rows = sorted([r for r in trows if "cold_us" in r], key=lambda r: r["cold_us"])[:6]
                hot_best = None
                best[layer + "_top"] = []
                for r in ok_rows:
                    cf = next(x for x in candidates(layer, ctx, B) if x.name == r["cfg"])
                    best[layer + "_top"].append(cf)
                    h = hot_us(c.ours(cf))
                    r["hot_us"] = round(h, 2)
                    if hot_best is None or h < hot_best[1]:
                        hot_best = (cf, h)
                row["best_hot"] = hot_best[0].name if hot_best else None
                row["ours_best_hot_us"] = round(hot_best[1], 2) if hot_best else None
                row["mb_per_us_cold"] = round(row["kv_mb_read"] / row["ours"]["cold_us"], 3)
                c._ref = None
                log({"shape": {k: v for k, v in row.items() if k != "tune"}})
                res["shapes"].append(row)
                if hot_best:
                    best[layer + "_hot"] = hot_best[0]
                dump()
            if a.no_step or a.smoke or "sliding" not in best or "full" not in best:
                continue
            # ---------------- one draft engine step
            P = passes.get(B, 10 if B <= 16 else 4)
            lmb = 66.0 if B > 32 else 33.0
            wl = torch.randn(int(lmb * 2**20 / 2), device=dev, dtype=torch.bfloat16)
            wh = torch.randn(int(a.head_mb * 2**20 / 2), device=dev, dtype=torch.bfloat16)
            wout = torch.empty(1 << 16, device=dev, dtype=torch.float32)
            S, F = cases["sliding"], cases["full"]
            v_served_s = S.v3d if B <= 8 else S.v2d
            v_alt_s = S.v2d if B <= 8 else S.v3d
            ok2d_s = S.run_vllm("2d")[0] is not None
            s_cfgs = {"cold": best["sliding"], "hot": best.get("sliding_hot", best["sliding"])}
            f_cfg = best["full"]
            r = {"B": B, "ctx": ctx, "passes": P, "layer_mb": lmb, "sliding_cfg": {k: v.name for k, v in s_cfgs.items()},
                 "full_cfg": f_cfg.name}
            try:
                w_only = time_graph(step_graph(P, lambda p, li: None, wl, wh, wout))
                r["weights_only_us"] = round(w_only, 1)

                def rec(name, attn, ncalls):
                    t = time_graph(step_graph(P, attn, wl, wh, wout))
                    r[name] = {"step_us": round(t, 1), "attn_us": round(t - w_only, 1),
                               "us_per_call": round((t - w_only) / max(ncalls, 1), 2)}
                    return t

                rec("served", lambda p, li: v_served_s if li < 3 else F.v3d, 4 * P)
                if ok2d_s or B <= 8:
                    rec("alt", lambda p, li: v_alt_s if li < 3 else F.v3d, 4 * P)
                for tag, sc in s_cfgs.items():
                    o_s, o_s_rev = S.ours(sc), S.ours(sc, reverse=True)
                    o_f = F.ours(f_cfg)
                    rec(f"ours_{tag}", lambda p, li: o_s if li < 3 else o_f, 4 * P)
                    rec(f"ours_{tag}_rev", lambda p, li: (o_s_rev if (3 * p + li) % 2 else o_s) if li < 3 else o_f,
                        4 * P)
                    for k in (1, 2, 3):
                        rec(f"ours_{tag}_sliding_k{k}", lambda p, li, k=k: o_s if li < k else None, k * P)
                    if s_cfgs["hot"] == s_cfgs["cold"]:
                        break
                # in-step sweep (run 2: the cold / hot winners are not the in-step winners at 32 requests, where
                # reverse order on a split config reuses the previous call's tail in L2)
                o_f = F.ours(f_cfg)
                done = set(s_cfgs.values())
                for sc in best.get("sliding_top", [])[:5]:
                    if sc in done:
                        continue
                    o_s, o_s_rev = S.ours(sc), S.ours(sc, reverse=True)
                    rec(f"ours_sw[{sc.name}]", lambda p, li: o_s if li < 3 else o_f, 4 * P)
                    rec(f"ours_sw[{sc.name}]_rev",
                        lambda p, li: (o_s_rev if (3 * p + li) % 2 else o_s) if li < 3 else o_f, 4 * P)
                ks = {k: r[k]["step_us"] for k in r if k.startswith("ours_") and isinstance(r[k], dict)
                      and "sliding_k" not in k and "full_only" not in k}
                bk = min(ks, key=ks.get)
                r["best_variant"] = bk
                bs_name = bk.split("[")[1].split("]")[0] if "[" in bk else s_cfgs["hot" if "hot" in bk else "cold"].name
                bsc = next(x for x in [*s_cfgs.values(), *best.get("sliding_top", [])] if x.name == bs_name)
                brev = bk.endswith("_rev")
                o_s, o_s_rev = S.ours(bsc), S.ours(bsc, reverse=True)
                for fc in best.get("full_top", [])[1:4]:
                    o_f2 = F.ours(fc)
                    rec(f"ours_swf[{fc.name}]",
                        lambda p, li: ((o_s_rev if brev and (3 * p + li) % 2 else o_s) if li < 3 else o_f2), 4 * P)
                for k in (1, 2, 3):
                    rec(f"served_sliding_k{k}", lambda p, li, k=k: v_served_s if li < k else None, k * P)
                rec("ours_full_only", lambda p, li: F.ours(f_cfg) if li == 3 else None, P)
                rec("served_full_only", lambda p, li: F.v3d if li == 3 else None, P)
                ours_best = min(r[k]["step_us"] for k in r if k.startswith("ours_") and isinstance(r[k], dict)
                                and "sliding_k" not in k and "full_only" not in k)
                r["saved_us_per_step_vs_served"] = round(r["served"]["step_us"] - ours_best, 1)
                r["best_variant_final"] = next(k for k in r if k.startswith("ours_") and isinstance(r[k], dict)
                                               and r[k].get("step_us") == ours_best)
                for tag in ("ours_cold", "served"):
                    ks = [r.get(f"{tag}_sliding_k{k}", {}).get("step_us") for k in (1, 2, 3)] if tag != "served" else \
                        [r[f"served_sliding_k{k}"]["step_us"] for k in (1, 2, 3)]
                    if None not in ks:
                        r[f"{tag}_sliding_marginal_us"] = [round((ks[0] - w_only) / P, 2),
                                                           round((ks[1] - ks[0]) / P, 2),
                                                           round((ks[2] - ks[1]) / P, 2)]
            except Exception as ex:  # noqa: BLE001
                r["error"] = repr(ex)[:300]
            log({"step": r})
            res["steps"].append(r)
            dump()
            del wl, wh, cases, S, F
            torch.cuda.empty_cache()
    res["wall_s"] = round(time.time() - T0, 1)
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
