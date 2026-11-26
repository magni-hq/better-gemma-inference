"""Kernel lab: the TARGET model's chain-verify attention at the served shapes, against the KV-read floor.

Run on Modal inside the pinned vLLM image:
    g4bench modal script --path kernels/target_attn_bench.py --execute [-- --reqs 16,64 --ctxs 1536,8704]
What the lead config (...-ta6av7-llt-sk32-dfa) actually runs for the target's verify attention at >= 4 requests is
NOT vLLM's unified_attention: G4_TVA_CHAIN=global,sliding routes every chain-verify step with 2 <= max q_len <= 16
to the packed-head split-K Gluon kernel (kernels/tree_ctx_attn.py "tva", causal mask), with the variant / split
count of src/g4bench/patches/tree_spec.tva_default (min split tokens 128). This bench times
  served   tva with the served (variant, splits)
  tva      tva sweep (every variant x a split sweep), best kept
  vllm_2d / vllm_3d   vLLM 0.33 unified_attention forced 2D / 3D split-K (MAX_3D_QUERY_LEN 16 as max3d_qlen sets)
  ours     src/g4bench/patches/target_attn_rt.py if it exists and --ours is given
plus two floors:
  stream   device read bandwidth (Triton streaming read of a 4 GiB buffer; torch copy for reference)
  paged    a Triton kernel that only READS the same K/V pages of the case (same layout, same block tables), best of
           a split sweep: the achievable bandwidth for this exact access pattern.
Layers as served (server.log: kv cache group sizes (16, 16, 16, 16, 16, 64), "LBNHC" layout; tree_spec:
"head_dim 256, 8 KV heads, window 1024" / "head_dim 512, 1 KV heads, window 0"); 8 full + 40 sliding layers:
  sliding  cache (pages, 8, 16, 512) bf16 [page, kv head, slot, K|V]: 8 KV heads, head_dim 256, block 16, window 1024
  full     cache (pages, 1, 64, 1024) bf16: 1 KV head, head_dim 512, block 64
16 query heads, softmax scale 1 (Gemma 4 q/k norms), causal chain rows. Query rows per request as served:
  16 requests: q_len 11 (num_speculative_tokens_per_batch_size [16, 16, 10])
  64 requests: drafts 7, adaptive_verify verifies 4.5 per request on average -> per-request q_len cycling
               (8, 6, 5, 4, 7, 3, 6, 5) (mean 5.5, max 8), max_q 8 baked into the launch
Contexts: 1K / 8K prompts + about half of the 1K output -> 1536 / 8704 (seq_lens jittered down by up to 60).
Pages scattered (random permutation); sliding requests only own their window's pages (older entries -> page 0).
Cold: each graph rotates over `sets` disjoint page sets (>= --cold-mb of touched KV), so every call reads DRAM.
Numerics: served tva, vLLM 2D / 3D (and ours) vs an fp32 reference and vs each other.
Writes $G4_OUT_DIR/target_attn_bench.json (rewritten after every case).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time

import torch
import triton
import triton.language as tl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tree_ctx_attn as TA  # noqa: E402
from tree_verify_attn_bench import time_calls  # noqa: E402

T0 = time.time()
LAYERS = {
    "sliding": dict(kvh=8, d=256, bs=16, window=1024, heads=16, count=40),
    "full": dict(kvh=1, d=512, bs=64, window=0, heads=16, count=8),
}
SCALE = 1.0
QL64 = (8, 6, 5, 4, 7, 3, 6, 5)


def log(obj) -> None:
    obj = {"t": round(time.time() - T0, 1), **obj}
    print(json.dumps(obj, default=str), flush=True)


def cdiv(a, b):
    return -(-a // b)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ints = lambda s: [int(x) for x in s.split(",") if x]  # noqa: E731
    p.add_argument("--layers", default="sliding,full")
    p.add_argument("--reqs", type=ints, default=[16, 64])
    p.add_argument("--ctxs", type=ints, default=[1536, 8704])
    p.add_argument("--cold-mb", type=int, default=640)
    p.add_argument("--no-sweep", action="store_true", help="time only the served tva config")
    p.add_argument("--ours", action="store_true", help="also time src/g4bench/patches/target_attn_rt.py")
    p.add_argument("--ours-configs", default="", help="comma list passed to target_attn_rt.bench_configs")
    p.add_argument("--budget-s", type=float, default=1500.0)
    p.add_argument("--skip-stream", type=float, default=0.0, help="skip the stream floor, use this GB/s")
    p.add_argument("--skip-vllm", action="store_true")
    return p.parse_args(argv)


# ------------------------------------------------------------------------------------------------ served rule
def tva_default(kind, num_reqs, max_nodes, group, kvh, sms):
    """= src/g4bench/patches/tree_spec.tva_default (kind 'global' | 'sliding')."""
    V = TA.GLOBAL_VARIANTS if kind == "global" else TA.SLIDING_VARIANTS
    rows = max_nodes * group
    total = num_reqs * rows
    if kind == "global":
        if total <= 512:
            name = "t_m16_n64_c64_w1x4_s4"
        elif total <= 1200:
            name = "t_m32_n64_c64_w2x2_s4"
        else:
            pad = (cdiv(rows, 64) * 64 - rows) / rows
            name = "t_m64_n64_c64_w4x2_s3" if pad <= 0.25 or num_reqs >= 64 else "t_m32_n64_c64_w2x2_s4"
        progs = num_reqs * kvh * cdiv(rows, V[name].block_m)
        sp = sms // max(progs, 1)
    else:
        name = "t_m16_n64_c64_w1x4_s8" if total <= 100 else "t_m32_n64_c64_w2x2_s4"
        progs = num_reqs * kvh * cdiv(rows, V[name].block_m)
        sp = round(0.68 * sms / max(progs, 1))
    return name, max(1, min(32, sp))


# ------------------------------------------------------------------------------------------------ read floors
@triton.jit
def _stream_read(X, Out, n, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    base = pid.to(tl.int64) * BLOCK * ITERS
    for i in range(ITERS):
        offs = base + i * BLOCK + tl.arange(0, BLOCK)
        acc += tl.load(X + offs, mask=offs < n, other=0.0).to(tl.float32)
    tl.store(Out + pid, tl.sum(acc, axis=0))


@triton.jit
def _paged_read(K, V, BT, SL, CU, Out, stride_kb, stride_ks, stride_kh, stride_bt, n_splits,
                KVH: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, WINDOW: tl.constexpr,
                BLOCK_N: tl.constexpr):
    """Reads exactly the K and V rows request r's chain rows attend to (one KV head per program row)."""
    bh = tl.program_id(0)
    sp = tl.program_id(1)
    r = bh // KVH
    h = bh % KVH
    seq = tl.load(SL + r)
    ql = tl.load(CU + r + 1) - tl.load(CU + r)
    lo = 0
    if WINDOW > 0:
        lo = tl.maximum(seq - ql - WINDOW + 1, 0)
    n_tok = seq - lo
    per = tl.cdiv(tl.cdiv(n_tok, n_splits), BLOCK_N) * BLOCK_N
    a = lo + sp * per
    b = tl.minimum(a + per, seq)
    offs_d = tl.arange(0, D)
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for n0 in range(a, b, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        ok = offs_n < b
        page = tl.load(BT + r * stride_bt + offs_n // BS, mask=ok, other=0).to(tl.int64)
        row = page * stride_kb + (offs_n % BS).to(tl.int64) * stride_ks + h * stride_kh
        ptr = row[:, None] + offs_d[None, :]
        kt = tl.load(K + ptr, mask=ok[:, None], other=0.0).to(tl.float32)
        vt = tl.load(V + ptr, mask=ok[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(kt + vt, axis=1)
    tl.store(Out + bh * n_splits + sp, tl.sum(acc, axis=0))


def stream_floor(dev):
    n = 2 << 30   # 2 Gi bf16 elements = 4 GiB
    x = torch.empty(n, dtype=torch.bfloat16, device=dev)
    x.view(torch.int16).fill_(0x3C00)
    res = {}
    for BLOCK, ITERS, w in ((4096, 16, 8), (8192, 8, 8), (2048, 32, 4)):
        grid = cdiv(n, BLOCK * ITERS)
        out = torch.empty(grid, dtype=torch.float32, device=dev)
        us, mode = time_calls([lambda: _stream_read[(grid,)](x, out, n, BLOCK=BLOCK, ITERS=ITERS, num_warps=w)],
                              min_ms=200)
        res[f"read_b{BLOCK}_i{ITERS}_w{w}"] = round(n * 2 / us / 1e3, 1)
    y = torch.empty(n // 2, dtype=torch.bfloat16, device=dev)
    us, _ = time_calls([lambda: y.copy_(x[:n // 2])], min_ms=200)
    res["copy_rw_gbs"] = round(2 * (n // 2) * 2 / us / 1e3, 1)
    del x, y
    torch.cuda.empty_cache()
    res["read_gbs"] = max(v for k, v in res.items() if k.startswith("read_"))
    return res


# ------------------------------------------------------------------------------------------------ problem
class Pool:
    """`sets` disjoint page sets of the served layout [pages, kvh, block, K|V] (bf16) + one block table per set."""

    def __init__(self, layer, seqs, qls, sets, dev, seed=0):
        L = LAYERS[layer]
        bs, kvh, d, W = L["bs"], L["kvh"], L["d"], L["window"]
        g = torch.Generator(device="cpu").manual_seed(seed)
        B = len(seqs)
        nblk = cdiv(max(seqs), bs)
        need = []
        for s, ql in zip(seqs, qls):
            first = max(0, (s - ql - W) // bs) if W else 0   # sliding: only window pages are live
            need.append((first, cdiv(s, bs)))
        per_set = sum(b - a for a, b in need)
        perm = (torch.randperm(per_set * sets, generator=g) + 1).to(torch.int32)
        self.bt = []
        i = 0
        for _ in range(sets):
            table = torch.zeros((B, nblk), dtype=torch.int32)
            for r, (a, b) in enumerate(need):
                table[r, a:b] = perm[i:i + b - a]
                i += b - a
            self.bt.append(table.to(dev))
        kv = torch.empty((per_set * sets + 1, kvh, bs, 2 * d), dtype=torch.bfloat16, device=dev)
        flat = kv.view(-1)
        step = 1 << 26
        torch.manual_seed(seed)
        for o in range(0, flat.numel(), step):
            m = min(step, flat.numel() - o)
            flat[o:o + m] = torch.randn(m, device=dev, dtype=torch.bfloat16)
        self.kv = kv
        self.k, self.v = kv.transpose(1, 2).split(d, dim=-1)   # [pages, block, kvh, d], strides as served
        self.gb = kv.numel() * 2 / 1e9


class Case:
    def __init__(self, layer, R, ctx, args, dev, seed=0):
        L = LAYERS[layer]
        self.L, self.layer, self.R, self.ctx = L, layer, R, ctx
        self.qls = [11] * R if R <= 16 else [QL64[r % len(QL64)] for r in range(R)]
        self.max_q = max(self.qls)
        self.seqs = [ctx - (r * 37) % 61 + ql for r, ql in enumerate(self.qls)]
        W = L["window"]
        spans = [min(s, W + ql - 1) if W else s for s, ql in zip(self.seqs, self.qls)]
        self.touched = sum(spans) * L["kvh"] * L["d"] * 2 * 2
        self.flops = sum(4 * ql * L["heads"] * sp * L["d"] for ql, sp in zip(self.qls, spans))  # upper (no mask)
        self.sets = max(2, min(64, cdiv(args.cold_mb * 2**20, self.touched)))
        self.n_cold = self.sets * cdiv(16, self.sets) if self.sets < 16 else self.sets
        self.pool = Pool(layer, self.seqs, self.qls, self.sets, dev, seed)
        T = sum(self.qls)
        torch.manual_seed(seed + 1)
        # Gemma 4 normalises q and k (RMS norm, scale 1): unit-variance q rows / sqrt(d) keep logits O(1)-ish
        self.q = (torch.randn(T, L["heads"], L["d"], device=dev) * (1.0 / math.sqrt(L["d"])) * 2.0).to(torch.bfloat16)
        self.cu = torch.tensor([0] + list(torch.tensor(self.qls).cumsum(0)), dtype=torch.int32, device=dev)
        self.sl = torch.tensor(self.seqs, dtype=torch.int32, device=dev)
        self.out = torch.empty_like(self.q)
        self.kd = torch.ones(1, dtype=torch.float32, device=dev).expand(R, L["kvh"])
        self.group = L["heads"] // L["kvh"]
        self.kind = "global" if layer == "full" else "sliding"

    def reference(self, s=0):
        """fp32 attention of set s (vLLM chain semantics: row i of request r sits at seq - ql + i)."""
        L, bs = self.L, self.L["bs"]
        bt = self.pool.bt[s]
        out = torch.zeros(self.q.shape, dtype=torch.float32, device=self.q.device)
        for r in range(self.R):
            sl, ql = self.seqs[r], self.qls[r]
            pages = bt[r, :cdiv(sl, bs)].long()
            k = self.pool.k[pages].reshape(-1, L["kvh"], L["d"])[:sl].float()
            v = self.pool.v[pages].reshape(-1, L["kvh"], L["d"])[:sl].float()
            k = k.repeat_interleave(self.group, dim=1)
            v = v.repeat_interleave(self.group, dim=1)
            a = int(self.cu[r])
            qb = self.q[a:a + ql].float()
            sc = torch.einsum("thd,shd->hts", qb, k) * SCALE
            qpos = (sl - ql) + torch.arange(ql, device=k.device)
            kpos = torch.arange(sl, device=k.device)
            m = kpos[None, :] <= qpos[:, None]
            if L["window"]:
                m &= (qpos[:, None] - kpos[None, :]) < L["window"]
            sc = sc.masked_fill(~m[None], float("-inf"))
            out[a:a + ql] = torch.einsum("hts,shd->thd", torch.softmax(sc, dim=-1), v)
        return out

    # ---- calls (each returns a list of n_cold closures rotating over the page sets)
    def tva_calls(self, var, ns, out=None):
        ws = TA.alloc_workspace(self.R, self.L["kvh"], ns, self.max_q, self.group, self.L["d"], var, self.q.device)
        o = self.out if out is None else out
        W = self.L["window"]

        def mk(i):
            bt = self.pool.bt[i % self.sets]
            return lambda: TA.tva_attention(self.q, self.pool.k, self.pool.v, bt, self.sl, self.cu, None, None, o,
                                            SCALE, W, self.max_q, ns, var, ws, 128, mask=0)
        return [mk(i) for i in range(self.n_cold)]

    def vllm_calls(self, ua, three_d, out=None):
        W = self.L["window"]
        o = self.out if out is None else out
        dp = triton.next_power_of_2(self.L["d"])
        T, H = self.q.shape[0], self.L["heads"]
        segs = 16
        so = torch.empty((T, H, segs, dp), dtype=torch.float32, device=self.q.device)
        sm = torch.empty((T, H, segs), dtype=torch.float32, device=self.q.device)
        se = torch.empty((T, H, segs), dtype=torch.float32, device=self.q.device)

        def mk(i):
            bt = self.pool.bt[i % self.sets]

            def f():
                kw = {}
                if three_d:
                    kw = dict(seq_threshold_3D=1 << 30, num_par_softmax_segments=segs, softmax_segm_output=so,
                              softmax_segm_max=sm, softmax_segm_expsum=se)
                else:
                    kw = dict(seq_threshold_3D=None)
                ua(q=self.q, k=self.pool.k, v=self.pool.v, out=o, cu_seqlens_q=self.cu, max_seqlen_q=self.max_q,
                   seqused_k=self.sl, max_seqlen_k=max(self.seqs), softmax_scale=SCALE, causal=True,
                   window_size=(W - 1, 0) if W else (-1, -1), block_table=bt, softcap=0, q_descale=None,
                   k_descale=self.kd, v_descale=self.kd, **kw)
            return f
        return [mk(i) for i in range(self.n_cold)]

    def paged_calls(self, ns, block_n):
        L = self.L
        out = torch.empty(self.R * L["kvh"] * ns, dtype=torch.float32, device=self.q.device)
        k = self.pool.k

        def mk(i):
            bt = self.pool.bt[i % self.sets]
            return lambda: _paged_read[(self.R * L["kvh"], ns)](
                k, self.pool.v, bt, self.sl, self.cu, out, k.stride(0), k.stride(1), k.stride(2), bt.stride(0), ns,
                KVH=L["kvh"], D=L["d"], BS=L["bs"], WINDOW=L["window"], BLOCK_N=block_n, num_warps=8)
        return [mk(i) for i in range(self.n_cold)]


def err(a, b):
    return float((a.float() - b.float()).abs().max())


def load_ours():
    path = os.path.join(HERE, "..", "src", "g4bench", "patches", "target_attn_rt.py")
    if not os.path.exists(path):
        return None
    spec = importlib.util.spec_from_file_location("target_attn_rt", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ one case
def mixed_numerics(ours, dev, sms):
    """Ours vs fp32 on a ragged batch: an empty request (graph padding), q_len 1..16, contexts 40..9000."""
    rows = []
    for layer in ("sliding", "full"):
        L = LAYERS[layer]

        class _A:
            cold_mb = 1
        c = Case(layer, 6, 1000, _A, dev, seed=5)
        qls = [11, 0, 3, 16, 1, 11]
        ctxs = [1500, 0, 9000, 300, 2048, 40]
        c.qls, c.max_q = qls, max(qls)
        c.seqs = [x + ql for x, ql in zip(ctxs, qls)]
        c.pool = Pool(layer, [max(s, 1) for s in c.seqs], [max(q, 1) for q in qls], 1, dev, seed=9)
        T = sum(qls)
        c.q = (torch.randn(T, L["heads"], L["d"], device=dev) * (2.0 / math.sqrt(L["d"]))).to(torch.bfloat16)
        c.cu = torch.tensor([0] + list(torch.tensor(qls).cumsum(0)), dtype=torch.int32, device=dev)
        c.sl = torch.tensor(c.seqs, dtype=torch.int32, device=dev)
        ref = c.reference(0)
        for cfg in ours.bench_configs(c.kind, 6, c.max_q, L["d"], L["kvh"], c.group, sms):
            row = {"check": "mixed", "layer": layer, "cfg": str(cfg)}
            try:
                st = ours.Workspace(6, L["kvh"], c.max_q, c.group, L["d"], cfg, dev)
                o = torch.full_like(c.q, float("nan"))
                ours.target_attention(c.q, c.pool.k, c.pool.v, o, c.pool.bt[0], c.sl, c.cu, c.max_q, L["window"],
                                      SCALE, cfg, st)
                o2 = torch.full_like(c.q, float("nan"))
                ours.target_attention(c.q, c.pool.k, c.pool.v, o2, c.pool.bt[0], c.sl, c.cu, c.max_q, L["window"],
                                      SCALE, cfg, st)
                torch.cuda.synchronize()
                row["max_abs_vs_fp32"] = err(o, ref)
                row["nan"] = int(torch.isnan(o).sum())
                row["repeat_bitwise"] = bool(torch.equal(o, o2))
            except Exception as e:  # noqa: BLE001
                row["error"] = repr(e)[:500]
            log(row)
            rows.append(row)
    return rows


def run_case(ua, ours, layer, R, ctx, args, dev, sms, floor_gbs):
    c = Case(layer, R, ctx, args, dev, seed=R * 7 + ctx)
    base = {"layer": layer, "reqs": R, "ctx": ctx, "q_lens": "11" if R <= 16 else "cyc8654736 5 (mean 5.5)",
            "max_q": c.max_q, "touched_mb": round(c.touched / 1e6, 2), "sets": c.sets, "pool_gb": round(c.pool.gb, 2)}
    log({**base, "stage": "start"})
    res = {}

    def rec(name, us, extra=None, mode="graph"):
        res[name] = {"us": round(us, 2), "mode": mode, "kv_gbs": round(c.touched / us / 1e3, 1),
                     "pct_of_stream_read": round(100 * c.touched / us / 1e3 / floor_gbs, 1),
                     "tflops_upper": round(c.flops / us / 1e6, 1), **(extra or {})}

    # paged-read floor
    best = None
    for bn in (16, 32) if c.L["d"] == 512 else (32, 64):
        for ns in sorted({1, 2, 4, cdiv(2 * sms, R * c.L["kvh"]), cdiv(4 * sms, R * c.L["kvh"])}):
            us, _ = time_calls(c.paged_calls(ns, bn))
            if best is None or us < best[0]:
                best = (us, ns, bn)
    rec("paged_read_floor", best[0], {"splits": best[1], "block_n": best[2]})

    # served tva
    name, sp = tva_default(c.kind, R, c.max_q, c.group, c.L["kvh"], sms)
    V = TA.GLOBAL_VARIANTS if c.kind == "global" else TA.SLIDING_VARIANTS
    us, mode = time_calls(c.tva_calls(V[name], sp))
    rec("tva_served", us, {"variant": name, "splits": sp}, mode)

    # tva sweep
    if not args.no_sweep:
        sweep = {}
        for vn, var in V.items():
            if time.time() - T0 > args.budget_s:
                break
            if TA.fit_error(var, c.L["d"], c.group):
                continue
            progs = R * c.L["kvh"] * cdiv(c.max_q * c.group, var.block_m)
            cands = {1, 2, 3, 4, 6, 8}
            for kw in (1, 2):
                cands.add(max(1, (kw * sms) // max(progs, 1)))
            for ns in sorted(x for x in cands if 1 <= x <= 32):
                try:
                    sweep[f"{vn}/S{ns}"] = round(time_calls(c.tva_calls(var, ns))[0], 2)
                except Exception as e:  # noqa: BLE001
                    sweep[f"{vn}/S{ns}"] = repr(e)[:120]
        ok = {k: v for k, v in sweep.items() if isinstance(v, float)}
        if ok:
            b = min(ok, key=ok.get)
            rec("tva_best", ok[b], {"config": b})
        res["tva_sweep"] = sweep

    # vLLM
    if ua is not None:
        for three_d in (False, True):
            k = "vllm_3d" if three_d else "vllm_2d"
            try:
                us, mode = time_calls(c.vllm_calls(ua, three_d))
                rec(k, us, None, mode)
            except Exception as e:  # noqa: BLE001
                res[k] = {"error": repr(e)[:300]}

    # ours
    if ours is not None:
        cfgs = ours.bench_configs(c.kind, R, c.max_q, c.L["d"], c.L["kvh"], c.group, sms,
                                  [x for x in args.ours_configs.split(",") if x])
        obest = None
        osweep = {}
        for cfg in cfgs:
            try:
                st = ours.Workspace(R, c.L["kvh"], c.max_q, c.group, c.L["d"], cfg, dev)

                def mk(i, cfg=cfg, st=st):
                    bt = c.pool.bt[i % c.sets]
                    return lambda: ours.target_attention(c.q, c.pool.k, c.pool.v, c.out, bt, c.sl, c.cu, c.max_q,
                                                         c.L["window"], SCALE, cfg, st)
                us, mode = time_calls([mk(i) for i in range(c.n_cold)])
                osweep[str(cfg)] = round(us, 2) if mode == "graph" else f"{us:.2f} ({mode})"
                if obest is None or us < obest[0]:
                    obest = (us, cfg, mode)
            except Exception as e:  # noqa: BLE001
                osweep[str(cfg)] = repr(e)[:200]
        res["ours_sweep"] = osweep
        if obest:
            rec("ours", obest[0], {"config": str(obest[1])}, obest[2])

    # numerics on set 0
    num = {}
    try:
        ref = c.reference(0)
        outs = {}
        o = torch.full_like(c.q, float("nan"))
        c.tva_calls(V[name], sp, out=o)[0]()
        outs["tva_served"] = o
        if ua is not None:
            for three_d in (False, True):
                o = torch.full_like(c.q, float("nan"))
                c.vllm_calls(ua, three_d, out=o)[0]()
                outs["vllm_3d" if three_d else "vllm_2d"] = o
        if ours is not None and res.get("ours"):
            cfg = obest[1]
            st = ours.Workspace(R, c.L["kvh"], c.max_q, c.group, c.L["d"], cfg, dev)
            o = torch.full_like(c.q, float("nan"))
            ours.target_attention(c.q, c.pool.k, c.pool.v, o, c.pool.bt[0], c.sl, c.cu, c.max_q, c.L["window"],
                                  SCALE, cfg, st)
            outs["ours"] = o
        torch.cuda.synchronize()
        for k, o in outs.items():
            num[f"{k}_vs_fp32"] = err(o, ref)
            num[f"{k}_nan"] = int(torch.isnan(o).sum())
        num["ref_absmax"] = float(ref.abs().max())
        num["bf16_rounding_of_ref"] = err(ref.to(torch.bfloat16), ref)
        if "vllm_2d" in outs:
            for k, o in outs.items():
                if k != "vllm_2d":
                    num[f"{k}_vs_vllm_2d"] = err(o, outs["vllm_2d"])
    except Exception as e:  # noqa: BLE001
        num["error"] = repr(e)[:400]
    row = {**base, **res, "numerics": num}
    log(row)
    del c
    torch.cuda.empty_cache()
    return row


def main(argv=None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    out_dir = os.environ.get("G4_OUT_DIR", ".")
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    sms = props.multi_processor_count
    info = {"gpu": props.name, "sm": f"{props.major}.{props.minor}", "sms": sms, "torch": torch.__version__,
            "triton": triton.__version__, "args": vars(args), "gluon_err": TA.GLUON_ERROR,
            "l2_mb": getattr(props, "L2_cache_size", 0) / 2**20}
    ua = None
    try:
        if args.skip_vllm:
            raise RuntimeError("skipped")
        from vllm.v1.attention.ops import triton_unified_attention as tua
        from vllm.v1.attention.ops.triton_unified_attention import unified_attention as ua
        tua.MAX_3D_QUERY_LEN = 16
    except Exception as e:  # noqa: BLE001
        info["vllm_import_error"] = repr(e)[:400]
    ours = load_ours() if args.ours else None
    info["ours"] = ours is not None
    torch.manual_seed(0)
    info["stream"] = stream_floor(dev) if not args.skip_stream else {"read_gbs": args.skip_stream}
    log(info)
    floor = info["stream"]["read_gbs"]
    rows = []
    if ours is not None:
        info["mixed_numerics"] = mixed_numerics(ours, dev, sms)
    path = os.path.join(out_dir, "target_attn_bench.json")
    for R in args.reqs:
        for ctx in args.ctxs:
            for layer in [x for x in args.layers.split(",") if x in LAYERS]:
                if time.time() - T0 > args.budget_s:
                    break
                try:
                    rows.append(run_case(ua, ours, layer, R, ctx, args, dev, sms, floor))
                except Exception as e:  # noqa: BLE001
                    rows.append({"layer": layer, "reqs": R, "ctx": ctx, "error": repr(e)[:600]})
                    log(rows[-1])
                    torch.cuda.empty_cache()
                with open(path, "w") as f:
                    json.dump({"info": info, "rows": rows}, f, indent=1)
    # per decode step (8 full + 40 sliding)
    step = []
    for R in args.reqs:
        for ctx in args.ctxs:
            g = {r["layer"]: r for r in rows if r.get("reqs") == R and r.get("ctx") == ctx and "error" not in r}
            if len(g) < 2:
                continue
            e = {"reqs": R, "ctx": ctx}
            for k in ("paged_read_floor", "tva_served", "tva_best", "vllm_2d", "vllm_3d", "ours"):
                if all(isinstance(g[x].get(k), dict) and "us" in g[x][k] for x in g):
                    e[f"{k}_ms"] = round(sum(LAYERS[x]["count"] * g[x][k]["us"] for x in g) / 1000, 3)
            step.append(e)
    log({"per_step": step})
    info["wall_s"] = round(time.time() - T0, 1)
    with open(path, "w") as f:
        json.dump({"info": info, "rows": rows, "per_step": step}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
