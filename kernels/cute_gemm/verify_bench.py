"""Kernel lab: BF16 GEMMs at spec-decode VERIFY row counts, under CUDA graphs, cuBLAS 13.10 vs CuTe DSL sm_120.

Run on Modal:  g4bench modal script --path kernels/cute_gemm/verify_bench.py --max-usd 2 --execute -- --m=80,176,320
Goal: does any CuTe sm_120 kernel beat the serving cuBLAS (13.10, preloaded as the server does) on the per-forward
linear total of Gemma 4 12B's target at M = verify rows (16 requests x 11 = 176, 64 x 5 = 320, ...)?

Per (shape, M) every variant is timed inside ONE CUDA graph of back-to-back calls that cycle through enough weight
copies to exceed the 128 MB L2 (each call reads its weight from DRAM, as a real forward does); us per call, median of
5 x 10 replays. Variants:
  cublas            F.linear (vLLM's unquantized BF16 linear)
  <tile>            kernels/cute_gemm/dense_gemm.py (vendored CUTLASS v4.8.0 example: persistent, warp-specialised,
                    TMA + mma.sync), CTA tile <tile>; ``swap.`` = A/B swapped (weight rows on the tile's M)
  <tile>.sk<s>      split-K by s through the kernel's batch mode L (K/s slices as L, FP32 partials [s, M, N]) + one
                    Triton reduce-and-cast kernel; fills SMs when M x N alone gives too few tiles
  gate_up only:     op = cuBLAS on the interleaved weight + the fused_mlp patch's GELU*mul kernel (today's serving
                    path below its M threshold), fused.<tile> = kernels/cute_gemm/fused_gemm.py (GELU*mul epilogue)
Exactness: dense outputs vs an FP32 reference (max abs err <= 4 x cuBLAS's own + 1e-2); fused vs the unfused BF16
reference (rel err <= 0.02, the patch's load check). Writes $G4_OUT_DIR/verify_bench.json after every shape.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
KERNELS = os.path.dirname(HERE)
REPO = os.path.dirname(KERNELS)
OUT = os.environ.get("G4_OUT_DIR", ".")
sys.path.insert(0, KERNELS)

# (name, N, K, count per forward of the 48-layer target); lm_head once per forward (all verify rows)
SHAPES = [
    ("sliding.qkv", 8192, 3840, 40),
    ("sliding.o", 3840, 4096, 40),
    ("global.qkv", 8704, 3840, 8),
    ("global.o", 3840, 8192, 8),
    ("mlp.gate_up", 30720, 3840, 48),
    ("mlp.down", 3840, 15360, 48),
    ("lm_head", 262144, 3840, 1),
]
DENSE = [  # (label, tile, swap, split_k)
    ("t64x128x64", (64, 128, 64), False, 1),
    ("t64x256x64", (64, 256, 64), False, 1),
    ("t128x128x64", (128, 128, 64), False, 1),
    ("swap.t128x64x64", (128, 64, 64), True, 1),
    ("swap.t128x128x64", (128, 128, 64), True, 1),
    ("swap.t256x64x64", (256, 64, 64), True, 1),
    ("t64x128x64.sk2", (64, 128, 64), False, 2),
    ("t64x128x64.sk4", (64, 128, 64), False, 4),
    ("swap.t128x64x64.sk2", (128, 64, 64), True, 2),
    ("swap.t128x64x64.sk4", (128, 64, 64), True, 4),
]
FUSED = {"fused.t64x128x64": (64, 128, 64), "fused.t64x256x64": (64, 256, 64),
         "fused.t128x128x64": (128, 128, 64), "fused.t128x256x64": (128, 256, 64)}
COLD_BYTES = 512 * 1024**2
BUDGET_S = float(os.environ.get("G4_BENCH_BUDGET_S", "480"))
T0 = time.time()
RES: dict = {"info": {}, "compiles": [], "rows": [], "per_forward": []}


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _reduce_cast(p_ptr, o_ptr, mn, S: tl.constexpr, BLOCK: tl.constexpr):
        # split-K epilogue: out[i] = bf16(sum_s partial[s, i]) (FP32 partials, one rounding)
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < mn
        acc = tl.load(p_ptr + offs, mask=mask, other=0.0)
        for i in tl.static_range(1, S):
            acc += tl.load(p_ptr + i * mn + offs, mask=mask, other=0.0)
        tl.store(o_ptr + offs, acc.to(tl.bfloat16), mask=mask)
except Exception:  # noqa: BLE001  (parent process / no GPU stack)
    triton = None


def emit(o) -> None:
    print(json.dumps(o), flush=True)


def dump() -> None:
    with open(os.path.join(OUT, "verify_bench.json"), "w") as f:
        json.dump(RES, f, indent=1)


def short(e: BaseException) -> str:
    return (type(e).__name__ + ": " + str(e)).replace("\n", " | ")[:300]


def main() -> int:
    import fused_mlp_bench as B
    if "--stock" not in sys.argv and not os.environ.get("G4_FMLP_CHILD"):
        return B.reexec_with_cublas(os.path.abspath(__file__))
    import torch
    import torch.nn.functional as F
    import triton

    arg = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in sys.argv[1:] if "=" in a}
    ms = [int(x) for x in arg.get("--m", "80,128,176,256,320,400").split(",")]
    only = set(arg["--shapes"].split(",")) if "--shapes" in arg else None
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    maps = open("/proc/self/maps").read()
    RES["info"] = {"gpu": props.name, "sms": props.multi_processor_count, "torch": torch.__version__,
                   "cublas_preloaded": "/tmp/newcublas" in maps, "M": ms}

    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    dg = load("g4_dense_gemm", os.path.join(HERE, "dense_gemm.py"))
    fg = load("g4_fused_gemm", os.path.join(HERE, "fused_gemm.py"))
    P = load("g4patch_runtime_fused_mlp", os.path.join(REPO, "src", "g4bench", "patches", "fused_mlp.py"))

    def stream():
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def ct(t, lead):
        return from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=lead)

    def fct(t):
        rows, cols = t.shape
        return ct(t.as_strided((rows, cols, 1), (t.stride(0), 1, rows * t.stride(0))), 1)

    def dense_ops(x, w, c, swap, s):
        """x [M,K], w [N,K] BF16; c = [s, M, N] (FP32 partials) or [M, N] output. K split into s slices as batch L."""
        m, k = x.shape
        n = w.shape[0]
        kk = k // s
        xa = x.as_strided((m, kk, s), (k, 1, kk))
        wb = w.as_strided((n, kk, s), (k, 1, kk))
        if not swap:
            return ct(xa, 1), ct(wb, 1), ct(c.as_strided((m, n, s), (n, 1, m * n)), 1)
        return ct(wb, 1), ct(xa, 1), ct(c.as_strided((n, m, s), (1, n, m * n)), 0)

    def reduce_cast(part, out):
        mn = out.numel()
        _reduce_cast[(triton.cdiv(mn, 1024),)](part, out, mn, S=part.shape[0], BLOCK=1024, num_warps=4)

    try:
        max_active = cutlass.utils.HardwareInfo().get_max_active_clusters(1)
    except Exception:  # noqa: BLE001
        max_active = props.multi_processor_count
    xs = torch.empty(256, 3840, device=dev, dtype=torch.bfloat16)
    wsm = torch.empty(8192, 3840, device=dev, dtype=torch.bfloat16)
    compiled = {}
    for label, tile, swap, s in DENSE:
        t0 = time.time()
        rec = {"config": label}
        try:
            c = torch.empty(s, 256, 8192, device=dev, dtype=torch.float32) if s > 1 else \
                torch.empty(256, 8192, device=dev, dtype=torch.bfloat16)
            kern = dg.Sm120GemmKernel(cutlass.Float32, tile, 4)
            with contextlib.redirect_stdout(io.StringIO()):
                compiled[label] = cute.compile(kern, *dense_ops(xs, wsm, c, swap, s), max_active, stream())
            rec["ok"] = True
        except (Exception, SystemExit) as e:  # noqa: BLE001
            rec.update(ok=False, error=short(e))
        rec["s"] = round(time.time() - t0, 2)
        RES["compiles"].append(rec)
        emit({"compile": rec})
    fused = {}
    wi = torch.empty(30720, 3840, device=dev, dtype=torch.bfloat16)
    oi = torch.empty(256, 15360, device=dev, dtype=torch.bfloat16)
    for label, tile in FUSED.items():
        try:
            kern = fg.Sm120FusedMlpKernel(cutlass.Float32, tile, round_inputs=True)
            with contextlib.redirect_stdout(io.StringIO()):
                fused[label] = cute.compile(kern, fct(xs), fct(wi), fct(oi),
                                            max_active, stream())
            RES["compiles"].append({"config": label, "ok": True})
        except (Exception, SystemExit) as e:  # noqa: BLE001
            RES["compiles"].append({"config": label, "ok": False, "error": short(e)})
    del xs, wsm, wi, oi

    def graph_us(calls) -> float:
        """calls: list of zero-arg fns (one per weight copy); one graph of >= 8 back-to-back calls cycling them."""
        reps = max(8, len(calls) * 2)
        s_ = torch.cuda.Stream()
        s_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_):
            for f in calls:
                f()
        torch.cuda.current_stream().wait_stream(s_)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for i in range(reps):
                calls[i % len(calls)]()
        g.replay()
        torch.cuda.synchronize()
        ts = []
        for _ in range(5):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(10):
                g.replay()
            b.record()
            torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) / (10 * reps) * 1000)
        del g
        return round(statistics.median(ts), 2)

    # pure-read bandwidth reference (no writes)
    buf = torch.empty(1024**3, device=dev, dtype=torch.uint8).view(torch.int32)
    RES["info"]["read_gbs"] = round(4 * buf.numel() / graph_us([lambda: torch.amax(buf)]) / 1e3, 1)
    del buf
    emit(RES["info"])
    torch.manual_seed(0)

    for name, n, k, count in SHAPES:
        if only and name not in only:
            continue
        if time.time() - T0 > BUDGET_S:
            emit({"skipped": name})
            continue
        w = (torch.randn(n, k, device=dev, dtype=torch.bfloat16) * 0.02)
        copies = max(2, -(-COLD_BYTES // (2 * n * k)))
        ws = [w] + [w.clone() for _ in range(copies - 1)]
        is_gu = name == "mlp.gate_up"
        if is_gu:
            for wc in ws:
                P.interleave_(wc)   # same storage, rows (gate j, up j) adjacent; cuBLAS on it = today's small-M path
        w32 = ws[0].float()
        for m in ms:
            x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
            row = {"shape": name, "M": m, "N": n, "K": k, "count": count, "copies": copies, "us": {}, "err": {}}
            if is_gu:
                ref = P.reference_act(x, ws[0]).float()
                scale = float(ref.abs().max())
                gu = [torch.empty(m, n, device=dev, dtype=torch.bfloat16) for _ in range(1)]
                out = torch.empty(m, n // 2, device=dev, dtype=torch.bfloat16)
                row["us"]["cublas"] = graph_us([lambda wc=wc: torch.mm(x, wc.t(), out=gu[0]) for wc in ws])
                row["us"]["op"] = graph_us([lambda wc=wc: P.gelu_pairs(torch.mm(x, wc.t(), out=gu[0]), out)
                                            for wc in ws])
                for label, fn in fused.items():
                    try:
                        o2 = torch.full_like(out, float("nan"))
                        ops = [(fct(x), fct(wc), fct(o2)) for wc in ws]
                        fn(*ops[0], stream())
                        torch.cuda.synchronize()
                        err = float((o2.float() - ref).abs().nan_to_num(nan=float("inf")).max()) / scale
                        row["err"][label] = round(err, 5)
                        if not err <= 0.02:
                            row["us"][label] = None
                            continue
                        row["us"][label] = graph_us([lambda o=o: fn(*o, stream()) for o in ops])
                    except Exception as e:  # noqa: BLE001
                        row["err"][label] = short(e)
            else:
                ref = F.linear(x.float(), w32)
                y = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
                err_c = float((F.linear(x, ws[0]).float() - ref).abs().max())
                tol = 4 * err_c + 1e-2
                row["err"]["cublas"] = round(err_c, 5)
                row["us"]["cublas"] = graph_us([lambda wc=wc: torch.mm(x, wc.t(), out=y) for wc in ws])
                for label, tile, swap, s in DENSE:
                    fn = compiled.get(label)
                    if fn is None or k % (s * 64) or (s > 1 and name == "lm_head"):
                        continue
                    try:
                        part = torch.empty(s, m, n, device=dev, dtype=torch.float32) if s > 1 else None
                        y2 = torch.full_like(y, float("nan"))
                        ops = [dense_ops(x, wc, part if s > 1 else y2, swap, s) for wc in ws]

                        def call(o, fn=fn, s=s, part=part, y2=y2):
                            fn(*o, stream())
                            if s > 1:
                                reduce_cast(part, y2)
                        call(ops[0])
                        torch.cuda.synchronize()
                        err = float((y2.float() - ref).abs().nan_to_num(nan=float("inf")).max())
                        row["err"][label] = round(err, 5)
                        if not err <= tol:
                            row["us"][label] = None
                            continue
                        row["us"][label] = graph_us([lambda o=o: call(o) for o in ops])
                    except (Exception, SystemExit) as e:  # noqa: BLE001
                        row["err"][label] = short(e)
                        try:
                            torch.cuda.synchronize()
                        except Exception as e2:  # noqa: BLE001
                            row["sticky"] = short(e2)
                            RES["rows"].append(row)
                            dump()
                            raise
            base = row["us"]["op" if is_gu else "cublas"]
            good = {lb: v for lb, v in row["us"].items() if v and lb not in ("cublas", "op")}
            if good:
                best = min(good, key=good.get)
                row.update(base=base, best=best, best_us=good[best], speedup=round(base / good[best], 3))
            wbytes = 2 * n * k
            row["base_gbs"] = round(wbytes / base / 1e3, 1)
            RES["rows"].append(row)
            emit({kk: row[kk] for kk in ("shape", "M", "base_gbs", "best", "best_us", "speedup") if kk in row}
                 | {"base": base})
        del w, ws, w32
        torch.cuda.empty_cache()
        dump()

    for m in ms:
        rs = [r for r in RES["rows"] if r["M"] == m]
        base = sum(r["base"] * r["count"] for r in rs if "base" in r) / 1e3
        best = sum(min(r["base"], r.get("best_us") or r["base"]) * r["count"] for r in rs if "base" in r) / 1e3
        pf = {"M": m, "shapes": len(rs), "base_ms": round(base, 3), "best_of_ms": round(best, 3),
              "gain_pct": round(100 * (base - best) / base, 2) if base else None}
        RES["per_forward"].append(pf)
        emit(pf)
    RES["info"]["elapsed_s"] = round(time.time() - T0, 1)
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
