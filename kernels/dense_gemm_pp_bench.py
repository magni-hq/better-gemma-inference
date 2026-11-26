"""Kernel lab: the dense CuTe prefill GEMM (kernels/cute_gemm/dense_gemm_pp.py) vs cuBLAS 13.10 on Gemma 4 12B's
qkv / o / down projections, plus fused gate_up tile options, at prefill sizes, on one card in one job.

Run on Modal inside the pinned vLLM image:
    g4bench modal script --path kernels/dense_gemm_pp_bench.py --execute [-- opts]
  --m=858,960,1024,1712,2048,4096,7234,8704   M list (rows of the prefill step; ``lo:hi:step`` ranges allowed)
  --cfg=a,b         dense configs ``d_t{BM}x{BN}x{BK}[_a{WM}x{WN}][_sb][_w{swizzle}][_rn]`` (default CONFIGS)
  --gcfg=a,b        fused gate_up configs (fused_mlp_pp_bench grammar, ``fg_`` / ``pp_``; default GCONFIGS; "" = none)
  --shapes=a,b      subset of SHAPES (default all, gate_up included)
  --rounds=5 --iters=24
  --watchdog=S      exit the job after S seconds (hang guard; 0 = off)

Timing (CUDA events, median over rounds, kernels interleaved within each round): ``iters`` back-to-back calls that
rotate over R copies of the weight (R x weight >= 256 MB, so weights come from DRAM as in a forward; L2 is 128 MB).
Numerics vs an fp32 reference (max / mean abs error) and vs cuBLAS (max abs difference, elements differing).
Summary per M: linear time per forward (counts of Gemma 4 12B: 40 sliding + 8 global layers) for cuBLAS and for the
best of {cuBLAS, each dense config} per shape. Writes $G4_OUT_DIR/dense_gemm_pp_bench.json after every M.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("G4_OUT_DIR", ".")
H, I = 3840, 15360
# name: (N, K, count per forward)
SHAPES = {
    "qkv_s": (8192, 3840, 40), "qkv_g": (8704, 3840, 8),
    "o_s": (3840, 4096, 40), "o_g": (3840, 8192, 8),
    "down": (3840, 15360, 48),
    "gate_up": (2 * I, 3840, 48),   # fused kernels (output [M, I]); cuBLAS row = GEMM + compiled GELU*mul
}
CONFIGS = ["d_t128x128x64", "d_t256x128x64", "d_t128x256x64_a2x4", "d_t128x192x64", "d_t128x128x64_a2x4",
           "d_t256x128x32", "d_t128x128x64_sb"]
GCONFIGS = ["fg_t128x128x64", "fg_t128x192x64", "fg_t128x256x64", "pp_t128x256x64_a2x4_vp_fb", "pp_t256x128x64_vp_fb"]
DRE = re.compile(r"^d_t(\d+)x(\d+)x(\d+)((?:_(?:a\d+x\d+|sb|w\d+|rn))*)$")


def parse_dense(name: str) -> dict:
    m = DRE.match(name)
    if not m:
        raise ValueError(f"bad dense config {name!r}")
    kw = {"tile_shape_mnk": tuple(int(v) for v in m.group(1, 2, 3))}
    for part in filter(None, m.group(4).split("_")):
        if part.startswith("a"):
            a, b = part[1:].split("x")
            kw["atom_layout"] = (int(a), int(b), 1)
        elif part == "sb":
            kw["sched"] = "base"
        elif part.startswith("w"):
            kw["swizzle_size"] = int(part[1:])
        elif part == "rn":
            kw["raster_along_m"] = False
    return kw


def main() -> int:
    if "--stock" not in sys.argv and not os.environ.get("G4_FMLP_CHILD"):
        sys.path.insert(0, HERE)
        from fused_mlp_bench import reexec_with_cublas
        return reexec_with_cublas(os.path.abspath(__file__))
    arg = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in sys.argv[1:] if "=" in a}
    wd = float(arg.get("--watchdog", "0"))
    if wd > 0:
        import threading

        def _bark():
            print(json.dumps({"watchdog": wd, "msg": "timeout, exiting"}), flush=True)
            os._exit(3)
        timer = threading.Timer(wd, _bark)
        timer.daemon = True   # never keeps a finished job alive
        timer.start()
    import torch
    import torch.nn.functional as F

    ms = []
    for part in arg.get("--m", "858,960,1024,1712,2048,4096,7234,8704").split(","):
        if ":" in part:   # lo:hi:step (inclusive)
            lo, hi, st = (int(v) for v in part.split(":"))
            ms += list(range(lo, hi + 1, st))
        elif part:
            ms.append(int(part))
    cfgs = [c for c in arg.get("--cfg", ",".join(CONFIGS)).split(",") if c]
    gcfgs = [c for c in arg.get("--gcfg", ",".join(GCONFIGS)).split(",") if c]
    shapes = [s for s in arg.get("--shapes", ",".join(SHAPES)).split(",") if s]
    rounds = int(arg.get("--rounds", "5"))
    iters = int(arg.get("--iters", "24"))

    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    info = {"gpu": props.name, "sms": props.multi_processor_count, "torch": torch.__version__,
            "ld_preload": os.environ.get("LD_PRELOAD", ""), "configs": cfgs, "gconfigs": gcfgs, "shapes": shapes}
    torch.backends.cuda.matmul.allow_tf32 = False

    sys.path.insert(0, os.path.join(HERE, "cute_gemm"))
    sys.path.insert(0, HERE)
    import cutlass
    import cutlass.cute as cute
    import cutlass.torch as cutlass_torch
    from cutlass.cute.runtime import from_dlpack
    import dense_gemm_pp as DG
    import fused_gemm as FG
    import fused_gemm_pp as PP
    from fused_mlp_pp_bench import parse_cfg
    print(json.dumps(info), flush=True)
    cstream = cutlass_torch.current_stream()
    max_active = cutlass.utils.HardwareInfo().get_max_active_clusters(1)

    def ct(t):
        rows, cols = t.shape
        return from_dlpack(t.as_strided((rows, cols, 1), (t.stride(0), 1, rows * t.stride(0))),
                           assumed_align=16).mark_layout_dynamic(leading_dim=1)

    compiles = []
    dfns: dict = {}
    xs = torch.empty(256, 4096, device=dev, dtype=torch.bfloat16)
    ws = torch.empty(3840, 4096, device=dev, dtype=torch.bfloat16)
    cs = torch.empty(256, 3840, device=dev, dtype=torch.bfloat16)
    for name in cfgs:
        t0, buf = time.time(), io.StringIO()
        try:
            kw = parse_dense(name)
            with contextlib.redirect_stdout(buf):
                dfns[name] = (kw["tile_shape_mnk"], cute.compile(DG.Sm120DenseGemmPPKernel(cutlass.Float32, **kw),
                                                                 ct(xs), ct(ws), ct(cs), max_active, cstream))
            compiles.append({"cfg": name, "s": round(time.time() - t0, 1), "printed": buf.getvalue().strip()[-60:]})
        except (Exception, SystemExit) as e:  # noqa: BLE001
            compiles.append({"cfg": name, "error": (type(e).__name__ + ": " + str(e))[-1500:]})
        print(json.dumps(compiles[-1]), flush=True)
    gfns: dict = {}
    if "gate_up" in shapes:
        xg = torch.empty(256, H, device=dev, dtype=torch.bfloat16)
        wg = torch.empty(2 * I, H, device=dev, dtype=torch.bfloat16)
        og = torch.empty(256, I, device=dev, dtype=torch.bfloat16)
        for name in gcfgs:
            t0, buf = time.time(), io.StringIO()
            try:
                mod, kw = parse_cfg(name)
                cls = FG.Sm120FusedMlpKernel if mod == "fg" else PP.Sm120FusedMlpPPKernel
                with contextlib.redirect_stdout(buf):
                    gfns[name] = cute.compile(cls(cutlass.Float32, **kw), ct(xg), ct(wg), ct(og), max_active, cstream)
                compiles.append({"cfg": name, "s": round(time.time() - t0, 1)})
            except (Exception, SystemExit) as e:  # noqa: BLE001
                compiles.append({"cfg": name, "error": (type(e).__name__ + ": " + str(e))[-1500:]})
            print(json.dumps(compiles[-1]), flush=True)
        del xg, wg, og
    del xs, ws, cs

    torch.manual_seed(0)
    weights = {}
    for s in shapes:
        n, k, _ = SHAPES[s]
        w0 = (torch.randn(n, k, device=dev, dtype=torch.float32) * (1.0 / k ** 0.5)).to(torch.bfloat16)
        if s == "gate_up":
            w0 = FG.interleave(w0)   # fused kernels read interleaved rows; cuBLAS row uses the same (same FLOPs)
        reps = max(1, min(8, -(-256 * 2**20 // (n * k * 2))))
        weights[s] = [w0] + [w0.clone() for _ in range(reps - 1)]
        info.setdefault("weight_copies", {})[s] = reps
    gelu_mul = torch.compile(lambda y: F.gelu(y[:, 0::2], approximate="tanh") * y[:, 1::2], dynamic=True)

    ev = lambda: torch.cuda.Event(enable_timing=True)  # noqa: E731
    rows, summary = [], []
    for m in ms:
        per_shape = {}
        for s in shapes:
            n, k, cnt = SHAPES[s]
            wl = weights[s]
            x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
            xc = ct(x)
            wcs = [ct(w) for w in wl]
            if s == "gate_up":
                ref = x.float() @ wl[0].float().t()
                ref = F.gelu(ref[:, 0::2], approximate="tanh") * ref[:, 1::2]
                y2 = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
                outn = I
                base = gelu_mul(F.linear(x, wl[0]))
                kfns = {"cublas": lambda j: gelu_mul(torch.mm(x, wl[j].t(), out=y2))}
                cand = {name: fn for name, fn in gfns.items()}
            else:
                ref = x.float() @ wl[0].float().t()
                y2 = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
                outn = n
                base = F.linear(x, wl[0])
                kfns = {"cublas": lambda j: torch.mm(x, wl[j].t(), out=y2)}
                cand = {name: fn for name, (tile, fn) in dfns.items() if n % tile[1] == 0 and k % tile[2] == 0}
            db = (base.float() - ref).abs()
            num = {"cublas": {"max_abs_err": db.max().item(), "mean_abs_err": db.mean().item()}}
            for name, fn in cand.items():
                out = torch.full((m, outn), float("nan"), device=dev, dtype=torch.bfloat16)
                co = ct(out)
                try:
                    fn(xc, wcs[0], co, cstream)
                    torch.cuda.synchronize()
                    if not torch.isfinite(out).all():
                        raise RuntimeError(f"non-finite: {int((~torch.isfinite(out)).sum())}")
                    d = (out.float() - ref).abs()
                    dc = (out.float() - base.float()).abs()
                    num[name] = {"max_abs_err": d.max().item(), "mean_abs_err": d.mean().item(),
                                 "max_abs_vs_cublas": dc.max().item(), "n_diff_vs_cublas": int((out != base).sum())}
                    kfns[name] = (lambda j, fn=fn, co=co: fn(xc, wcs[j], co, cstream))
                except Exception as e:  # noqa: BLE001
                    num[name] = {"error": repr(e)[:400]}
            del ref
            for fn in kfns.values():
                fn(0)
            torch.cuda.synchronize()
            th: dict = {kk: [] for kk in kfns}
            nw = len(wl)
            for r in range(rounds):
                order = list(kfns.items())
                if r % 2:
                    order.reverse()
                for kk, fn in order:
                    a_, b_ = ev(), ev()
                    a_.record()
                    for it in range(iters):
                        fn(it % nw)
                    b_.record()
                    torch.cuda.synchronize()
                    th[kk].append(a_.elapsed_time(b_) / iters)
            fl = 2 * m * n * k
            base_k = "cublas"
            if s == "gate_up":   # served today (lead -gu): fused 128x128 below 3072 rows, the PP kernel from 3072
                base_k = ("fg_t128x128x64" if m < 3072 else "pp_t256x128x64_vp_fb"
                          if -(-m // 256) * 256 == -(-m // 128) * 128 else "pp_t128x256x64_a2x4_vp_fb")
                base_k = base_k if base_k in th else "cublas"
            tb = statistics.median(th[base_k])
            best = (base_k, tb)
            for kk in kfns:
                h = statistics.median(th[kk])
                r_ = {"M": m, "shape": s, "kernel": kk, "ms": round(h, 5), "tflops": round(fl / h / 1e9, 1),
                      "spread": round((max(th[kk]) - min(th[kk])) / h, 4), "speedup_vs_served": round(tb / h, 4),
                      "served": base_k}
                r_.update(num.get(kk, {}))
                rows.append(r_)
                print(json.dumps(r_), flush=True)
                if h < best[1]:
                    best = (kk, h)
            for name in cand:
                if name not in kfns:
                    r_ = {"M": m, "shape": s, "kernel": name}
                    r_.update(num.get(name, {}))
                    rows.append(r_)
                    print(json.dumps(r_), flush=True)
            per_shape[s] = {"served": base_k, "cublas_ms": tb, "best": best[0], "best_ms": best[1], "count": cnt}
            del x, base, y2, kfns, wcs, xc
            torch.cuda.empty_cache()
        tot_c = sum(v["cublas_ms"] * v["count"] for v in per_shape.values())
        tot_b = sum(v["best_ms"] * v["count"] for v in per_shape.values())
        sm = {"M": m, "per_forward_served_ms": round(tot_c, 3), "per_forward_best_ms": round(tot_b, 3),
              "saved_ms": round(tot_c - tot_b, 3),
              "best": {s: [v["best"], round(v["cublas_ms"] / v["best_ms"], 4)] for s, v in per_shape.items()}}
        summary.append(sm)
        print(json.dumps(sm), flush=True)
        with open(os.path.join(OUT, "dense_gemm_pp_bench.json"), "w") as f:
            json.dump({"info": info, "compiles": compiles, "rows": rows, "summary": summary}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
