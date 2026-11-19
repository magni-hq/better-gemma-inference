"""Kernel lab: prefill attention v4 (kernels/prefill_attn_v4.py, chunk-streamed Gluon) vs v2's chosen configs, on
contiguous and paged (vLLM layout) KV, at TTFT-relevant shapes.

Run on Modal inside the pinned vLLM image:
  g4bench modal script --path kernels/prefill_attn_v4_bench.py --execute [-- ARGS]
  quick screen:  ... --execute -- --quick
Writes $G4_OUT_DIR/prefill_attn_v4_bench.json (rewritten after every row) and prints one JSON line per row.

Layers: global (head_dim 512, 16 q : 1 KV head, causal, x8 per forward, block size 64) by default; --layers
global,sliding adds sliding (head_dim 256, 16 q : 8 KV heads, window 1024, x40, block size 16).
Cases (--cases): batches of requests "ctx:q" joined by "+", e.g. "0:8192" (one fresh 8K prompt) or
"0:4096+6144:2048" (a fresh chunk next to a continued one). Default: 0:1024, 0:4096, 0:8192, 0:4096+6144:2048.
Layouts (--layouts): contig (K/V [S, KVH, D]; v2 = kernels/prefill_attn_v2.py ``prefill_attention``, one launch per
request) and paged (vLLM's [num_blocks, block_size, KVH, D] views of a [num_blocks, KVH, block_size, 2D] cache,
shuffled blocks; v2 = the serving launch ``prefill_gluon`` from src/g4bench/patches/prefill_attn_g4.py). Both layouts
hold the same K/V values. v4 runs the same kernel in both (PAGED constexpr).
Baselines: v2 gl_m32_n32_w2x2 (global) / gl_m64_n32_w4x1 (+ _kvs) (sliding), the D-064 / D-068 choices.
Numerics (mandatory, fp32 reference, TOL 3e-2 abs as the v2 bench): per variant and layout first a small batch
covering non-aligned / continued / window-crossing chunks (kernels/prefill_attn_v2_bench.py NUMERIC_CASES); for
paged v4 also the serving load-time check (``v2_self_check`` on the patch's ``v4:`` variant); then at every timed
case three 48-token query slices per request vs fp32, and all rows vs the v2 baseline. Any failure marks the
variant broken for that layer and layout (not timed again).
Timing: CUDA graph of 4 back-to-back launches, CUDA-event timed (eager fallback flagged), >= --min-ms. TFLOPS counts
only causal(/window)-valid (query, key) pairs: 4 x heads x head_dim x pairs.
--quick: global only, paged only, cases 0:8192 and 0:4096+6144:2048, the v2 baseline plus four v4 variants.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import prefill_attn_v2 as V2  # noqa: E402
import prefill_attn_v4 as V4  # noqa: E402
from g4bench.patches import prefill_attn_g4 as P  # noqa: E402

SCALE = 1.0  # Gemma 4: self.scaling = 1.0, no softcap
TOL = 3e-2
LAYERS = {
    "global": {"heads": 16, "kv_heads": 1, "head_dim": 512, "window": 0, "count": 8, "bs": 64},
    "sliding": {"heads": 16, "kv_heads": 8, "head_dim": 256, "window": 1024, "count": 40, "bs": 16},
}
V2_BASE = {"global": ["gl_m32_n32_w2x2"], "sliding": ["gl_m64_n32_w4x1", "gl_m64_n32_w4x1_kvs"]}
NUMERIC_BATCH = [(0, 100), (203, 77), (1500, 150), (40, 1100), (2048, 333)]  # (ctx, q) - one batch
DEFAULT_CASES = "0:1024,0:4096,0:8192,0:4096+6144:2048"
QUICK = {"layers": "global", "layouts": "paged", "cases": "0:8192,0:4096+6144:2048",
         "variants": "cs_m64_n64_c64_w4x2_s2,cs_m64_n64_c64_w4x2_s3,cs_m64_n32_c64_w4x2_s4,cs_m32_n64_c64_w2x2_s4"}


def log(obj) -> None:
    print(json.dumps(obj), flush=True)


def parse_cases(s: str) -> list[list[tuple[int, int]]]:
    out = []
    for case in [c for c in s.split(",") if c.strip()]:
        reqs = []
        for r in case.split("+"):
            ctx, q = r.split(":")
            reqs.append((int(ctx), int(q)))
        out.append(reqs)
    return out


def case_name(reqs) -> str:
    return "+".join(f"{c}:{q}" for c, q in reqs)


def valid_pairs(ctx: int, T: int, window: int) -> int:
    if window <= 0:
        return T * ctx + T * (T + 1) // 2
    return sum(min(p + 1, window) for p in range(ctx, ctx + T))


def time_calls(f, min_ms: float) -> tuple[float, str]:
    calls = [f] * 4
    for c in calls:
        c()
    torch.cuda.synchronize()
    mode = "graph"
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for c in calls[:2]:
                c()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for c in calls:
                c()
        run = g.replay
    except Exception:  # noqa: BLE001
        mode = "eager"
        torch.cuda.synchronize()

        def run():
            for c in calls:
                c()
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
    return st.elapsed_time(en) * 1000.0 / (reps * len(calls)), mode


class Batch:
    """Requests (ctx, q) with the same K/V values in a contiguous layout (k/v [S_total, KVH, D], request r's keys at
    rows [off_r, off_r + ctx_r + q_r)) and in vLLM's paged layout (shuffled blocks)."""

    def __init__(self, L, reqs, dev, seed=0):
        H, KVH, D, bs = L["heads"], L["kv_heads"], L["head_dim"], L["bs"]
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.reqs, self.window, self.H = reqs, L["window"], H
        self.seq = [c + q for c, q in reqs]
        self.qlens = [q for _, q in reqs]
        self.q0 = [sum(self.qlens[:i]) for i in range(len(reqs))]
        self.koff = [sum(self.seq[:i]) for i in range(len(reqs))]
        T, S = sum(self.qlens), sum(self.seq)
        self.T = T
        self.q = (torch.randn(T, H, D, generator=g) * (2.0 / math.sqrt(D))).to(torch.bfloat16).to(dev)
        self.k = torch.randn(S, KVH, D, generator=g).to(torch.bfloat16).to(dev)
        self.v = torch.randn(S, KVH, D, generator=g).to(torch.bfloat16).to(dev)
        # paged
        nblk = [-(-s // bs) for s in self.seq]
        num_blocks = sum(nblk) + 3
        perm = torch.randperm(num_blocks, generator=g)
        bt = torch.zeros(len(reqs), max(nblk) + 2, dtype=torch.int32)
        kv = torch.zeros(num_blocks, KVH, bs, 2 * D, dtype=torch.bfloat16, device=dev)
        self.key_cache, self.value_cache = kv.transpose(1, 2).split(D, dim=-1)
        used = 0
        for r, nb in enumerate(nblk):
            bt[r, :nb] = perm[used:used + nb].int()
            used += nb
            idx = torch.arange(self.seq[r])
            blocks = bt[r, idx // bs].long().to(dev)
            slots = (idx % bs).to(dev)
            self.key_cache[blocks, slots] = self.k[self.koff[r]:self.koff[r] + self.seq[r]]
            self.value_cache[blocks, slots] = self.v[self.koff[r]:self.koff[r] + self.seq[r]]
        self.bt = bt.to(dev)
        self.bt_contig = torch.tensor(self.koff, dtype=torch.int32, device=dev).view(-1, 1)
        qsl = [0]
        for n in self.qlens:
            qsl.append(qsl[-1] + n)
        self.qsl_list = qsl
        self.cu = torch.tensor(qsl, dtype=torch.int32, device=dev)
        self.seqs = torch.tensor(self.seq, dtype=torch.int32, device=dev)
        self.plan = P.plan_from_query_start_loc(qsl, len(reqs), T, max(self.qlens))
        self._work = {}
        self.pairs = sum(valid_pairs(c, q, self.window) for c, q in reqs)

    def work(self, G, block_m):
        key = (G, block_m)
        if key not in self._work:
            self._work[key] = V4.work_table(self.qlens, G, block_m, self.q.device)
        return self._work[key]

    def run(self, impl, out, layout):
        kind, v = impl
        if kind == "v4":
            work, n = self.work(self.H // self.k.shape[1], v.block_m)
            if layout == "paged":
                V4.prefill_v4(self.q, self.key_cache, self.value_cache, out, self.bt, self.cu, self.seqs, work, n, v,
                              self.window, SCALE, paged=True)
            else:
                V4.prefill_v4(self.q, self.k, self.v, out, self.bt_contig, self.cu, self.seqs, work, n, v,
                              self.window, SCALE, paged=False)
        elif layout == "paged":
            P.prefill_gluon(self.plan, self.q, self.key_cache, self.value_cache, out, self.bt, self.cu, self.seqs,
                            SCALE, self.window, v)
        else:
            for (ctx, ql), a, ko, s in zip(self.reqs, self.q0, self.koff, self.seq):
                V2.prefill_attention(self.q[a:a + ql], self.k[ko:ko + s], self.v[ko:ko + s], ctx, out[a:a + ql], v,
                                     window=self.window, scale=SCALE)

    def slices(self, n=48):
        """(request, first query token, count) slices: first, middle, last n tokens of every request."""
        out = []
        for r, ql in enumerate(self.qlens):
            m = min(n, ql)
            for t0 in sorted({0, max(0, ql // 2 - m // 2), ql - m}):
                out.append((r, t0, m))
        return out

    def reference(self, r, t0, n):
        ctx, a, ko, s = self.reqs[r][0], self.q0[r], self.koff[r], self.seq[r]
        return V4.reference_attention(self.q[a + t0:a + t0 + n], self.k[ko:ko + s], self.v[ko:ko + s], ctx + t0,
                                      SCALE, self.window)

    def max_err(self, out, refs) -> float:
        return max(float((out[self.q0[r] + t0:self.q0[r] + t0 + n].float() - ref).abs().max())
                   for (r, t0, n), ref in refs)


def impls(layer: str, names: str) -> list[tuple[str, str, object]]:
    """(label, kind, variant): the v2 baselines first, then the v4 variants (optionally filtered)."""
    out = []
    v2_lab = V2.GLOBAL_VARIANTS if layer == "global" else V2.SLIDING_VARIANTS
    v2_pat = P.V2_GLOBAL_VARIANTS if layer == "global" else P.V2_SLIDING_VARIANTS
    for n in V2_BASE[layer]:
        out.append(("v2:" + n, "v2", (v2_lab[n], v2_pat["v2:" + n])))
    want = set(n.removeprefix("v4:") for n in names.split(",") if n) if names else None
    for n, v in V4.variants_for(LAYERS[layer]["head_dim"]).items():
        if want is None or n in want:
            out.append(("v4:" + n, "v4", v))
    return out


def pick(kind, var, layout):
    """The variant object a launch path wants (v2: lab Variant for contig, patch V2Variant for paged)."""
    if kind == "v4":
        return var
    return var[0] if layout == "contig" else var[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--layers", default="global")
    ap.add_argument("--layouts", default="contig,paged")
    ap.add_argument("--cases", default=DEFAULT_CASES)
    ap.add_argument("--variants", default="", help="comma list of v4 variant names (default all for the layer)")
    ap.add_argument("--min-ms", type=float, default=30.0)
    ap.add_argument("--budget-s", type=float, default=540.0, help="no new measurement after this wall time")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if args.quick:
        for k, val in QUICK.items():
            setattr(args, k, val)
        args.min_ms = min(args.min_ms, 20.0)
    out_dir = os.environ.get("G4_OUT_DIR", ".")
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    import triton
    info = {"gpu": props.name, "sm": f"{props.major}.{props.minor}", "sms": props.multi_processor_count,
            "torch": torch.__version__, "triton": triton.__version__, "gluon_error": V4.GLUON_ERROR,
            "args": vars(args)}
    log(info)
    rows, checks, broken = [], [], {}
    layers = [x for x in args.layers.split(",") if x in LAYERS]
    layouts = [x for x in args.layouts.split(",") if x in ("contig", "paged")]

    def bkey(layer, layout):
        return f"{layer}:{layout}"

    def dump():
        info["wall_s"] = round(time.time() - T0, 1)
        summ = {}
        for r in rows:
            if "us" not in r or r["impl"] in broken.get(bkey(r["layer"], r["layout"]), {}):
                continue
            k = f"{r['layer']}:{r['layout']}:{r['case']}"
            s = summ.setdefault(k, {"v2_us": None, "best": None})
            if r["kind"] == "v2" and (s["v2_us"] is None or r["us"] < s["v2_us"]):
                s["v2_us"], s["v2_impl"], s["v2_tflops"] = r["us"], r["impl"], r["tflops"]
            if r["kind"] == "v4" and (s["best"] is None or r["us"] < s["us"]):
                s.update(best=r["impl"], us=r["us"], tflops=r["tflops"])
        for k, s in summ.items():
            if s.get("best") and s.get("v2_us"):
                layer = k.split(":")[0]
                s["speedup_vs_v2"] = round(s["v2_us"] / s["us"], 3)
                s["ms_saved_per_forward"] = round((s["v2_us"] - s["us"]) * LAYERS[layer]["count"] / 1e3, 2)
        with open(os.path.join(out_dir, "prefill_attn_v4_bench.json"), "w") as f:
            json.dump({"info": info, "checks": checks, "rows": rows, "broken": broken, "summary": summ}, f, indent=1)
        return summ

    # ---- numerics gate (compiles every variant once per layout)
    for layer in layers:
        L = LAYERS[layer]
        G = L["heads"] // L["kv_heads"]
        b = Batch(L, NUMERIC_BATCH, dev, seed=1)
        refs = [((r, t0, n), b.reference(r, t0, n)) for r, t0, n in b.slices(64)]
        for layout in layouts:
            broken[bkey(layer, layout)] = {}
            for label, kind, var in impls(layer, args.variants):
                row = {"check": "numerics", "layer": layer, "layout": layout, "impl": label}
                t = time.time()
                try:
                    if kind == "v4" and (err := V4.fit_error(var, L["head_dim"], G)):
                        raise ValueError(f"does not fit: {err}")
                    out = torch.full_like(b.q, float("nan"))
                    b.run((kind, pick(kind, var, layout)), out, layout)
                    torch.cuda.synchronize()
                    row["finite"] = bool(torch.isfinite(out).all())
                    row["max_abs_vs_ref"] = b.max_err(out, refs)
                    row["ok"] = row["finite"] and row["max_abs_vs_ref"] < TOL
                    if kind == "v4" and layout == "paged":   # the serving path's load-time check on the same kernel
                        tab = P.V4_GLOBAL_VARIANTS if layer == "global" else P.V4_SLIDING_VARIANTS
                        pv = tab.get("v4:" + label[3:])
                        if pv is None:
                            row["serving_check"] = "not in the patch tables"
                        else:
                            e = P.v2_self_check(pv, L["heads"], L["kv_heads"], L["head_dim"], L["window"], L["bs"],
                                                torch.bfloat16, dev, SCALE)
                            row["serving_check"] = e or "ok"
                            row["ok"] = row["ok"] and e is None
                except Exception as e:  # noqa: BLE001
                    row["ok"] = False
                    row["error"] = f"{type(e).__name__}: {e}"[-2000:]
                row["s"] = round(time.time() - t, 1)
                if not row["ok"]:
                    broken[bkey(layer, layout)][label] = (row.get("error") or json.dumps(row))[:400]
                checks.append(row)
                log(row)
            dump()
        del b, refs
        torch.cuda.empty_cache()

    # ---- timing
    for reqs in parse_cases(args.cases):
        for layer in layers:
            L = LAYERS[layer]
            b = Batch(L, reqs, dev)
            flops = 4 * L["heads"] * L["head_dim"] * b.pairs
            refs = [((r, t0, n), b.reference(r, t0, n)) for r, t0, n in b.slices(48)]
            for layout in layouts:
                bad = broken[bkey(layer, layout)]
                base_out = None
                for label, kind, var in impls(layer, args.variants):
                    if label in bad:
                        continue
                    if time.time() - T0 > args.budget_s:
                        log({"stopped": f"budget at {layer} {layout} {case_name(reqs)} {label}"})
                        log({"summary": dump()})
                        return 0
                    row = {"layer": layer, "layout": layout, "case": case_name(reqs), "impl": label, "kind": kind,
                           "valid_pairs": b.pairs}
                    v = pick(kind, var, layout)
                    try:
                        out = torch.full_like(b.q, float("nan"))
                        b.run((kind, v), out, layout)
                        torch.cuda.synchronize()
                        row["finite"] = bool(torch.isfinite(out).all())
                        row["max_abs_vs_ref"] = b.max_err(out, refs)
                        if base_out is None and kind == "v2":
                            base_out = out.clone()
                        elif base_out is not None:
                            row["max_abs_vs_v2"] = float((out.float() - base_out.float()).abs().max())
                        ok = row["finite"] and row["max_abs_vs_ref"] < TOL and row.get("max_abs_vs_v2", 0.0) < TOL
                        row["ok"] = ok
                        if not ok:
                            bad[label] = f"numerics {case_name(reqs)}: {json.dumps(row)}"[:400]
                        else:
                            o2 = torch.empty_like(b.q)
                            def call(v=v, o2=o2, kind=kind, b=b, lo=layout):
                                b.run((kind, v), o2, lo)
                            us, mode = time_calls(call, args.min_ms)
                            row.update({"us": round(us, 1), "timing": mode, "tflops": round(flops / (us * 1e6), 1),
                                        "ms_per_forward": round(us * L["count"] / 1e3, 2)})
                    except Exception as e:  # noqa: BLE001
                        row["error"] = f"{type(e).__name__}: {e}"[-1500:]
                        bad[label] = row["error"][:400]
                    row["elapsed_s"] = round(time.time() - T0, 1)
                    rows.append(row)
                    log(row)
                    dump()
                del base_out
            del b, refs
            torch.cuda.empty_cache()
    log({"summary": dump()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
