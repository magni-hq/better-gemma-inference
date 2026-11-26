"""Kernel lab: prefill-size tile / stage / warp-layout / raster sweep of the fused gate_up + GELU_tanh*mul CuTe kernel.

Run on Modal inside the pinned vLLM image:
    g4bench modal script --path kernels/fused_mlp_tile_sweep.py --execute [-- opts]
  --m=2048,4096,7234,8704   M list
  --cfg=a,b                 fused configs (grammar below); default CONFIGS
  --down=t128x128x64,...    CuTe dense tiles for the down GEMM (measurement only); --down= for none
  --rounds=3 --iters=12 --cold-iters=8
Config grammar: ``t{BM}x{BN}x{BK}`` [``_s{max stages}``] [``_a{M}x{N}`` warp atom layout] [``_rn`` raster along N]
[``_w{swizzle}``] [``_eg`` timing-only epilogue that stores BF16(gate)]. BN counts interleaved weight rows (BN/2 outputs).
``cur`` = the served choice (t128x128x64 below M = 3072, t128x256x64 from 3072).

Same harness as kernels/fused_mlp_bench.py: cuBLAS 13.10 side-installed and preloaded (as serving's G4_CUBLAS=13.10),
baseline = torch.mm into [M, 30720] + torch.compile'd GELU_tanh*mul. Shapes from Gemma 4 12B: x [M, 3840], gate_up
weight [30720, 3840] (interleaved copy for the fused kernel), down weight [3840, 15360].
Timing (CUDA events, median): hot = ``iters`` back-to-back calls per sample, ``rounds`` samples interleaved over all
kernels; cold = each call timed alone after a 384 MB scrub write (L2 is 128 MB), median of ``cold-iters``.
Numerics: every fused config vs an fp32 reference (max / mean abs err) and vs the served kernel's output (element
count that differs: the k-order of the fp32 accumulation is the same for every tile, so 0 is expected).
Writes $G4_OUT_DIR/fused_mlp_tile_sweep.json after every M.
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
K, I = 3840, 15360
BIG_TILE_M = 3072   # src/g4bench/patches/fused_mlp.py

CONFIGS = [
    "t128x128x64", "t128x256x64",                       # served
    "t128x256x32", "t128x256x32_s3",
    "t128x256x64_a2x4", "t128x256x32_a2x4",
    "t256x128x64", "t256x128x32", "t256x128x32_a8x1", "t256x128x64_a8x1",
    "t128x192x64", "t128x192x32",
    "t128x256x64_rn", "t128x256x64_w2", "t128x256x64_w4", "t128x256x64_w8", "t128x256x32_w4",
    "t128x256x64_eg",                                    # diagnostic: epilogue cost
]
DOWN_TILES = ["t128x128x64", "t256x128x32", "t128x128x32"]

CFG_RE = re.compile(r"^t(\d+)x(\d+)x(\d+)((?:_(?:s\d+|a\d+x\d+|rn|w\d+|eg))*)$")


def parse_cfg(name: str) -> dict:
    m = CFG_RE.match(name)
    if not m:
        raise ValueError(f"bad config {name!r}")
    kw = {"tile_shape_mnk": tuple(int(v) for v in m.group(1, 2, 3))}
    for part in filter(None, m.group(4).split("_")):
        if part.startswith("s"):
            kw["max_ab_stage"] = int(part[1:])
        elif part.startswith("a"):
            a, b = part[1:].split("x")
            kw["atom_layout"] = (int(a), int(b), 1)
        elif part == "rn":
            kw["raster_along_m"] = False
        elif part.startswith("w"):
            kw["swizzle_size"] = int(part[1:])
        elif part == "eg":
            kw["epilogue"] = "store_gate"
    return kw


def main() -> int:
    if "--stock" not in sys.argv and not os.environ.get("G4_FMLP_CHILD"):
        sys.path.insert(0, HERE)
        from fused_mlp_bench import reexec_with_cublas
        return reexec_with_cublas(os.path.abspath(__file__))
    import torch
    import torch.nn.functional as F

    arg = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in sys.argv[1:] if "=" in a}
    ms = [int(x) for x in arg.get("--m", "2048,4096,7234,8704").split(",")]
    cfgs = [c for c in arg.get("--cfg", ",".join(CONFIGS)).split(",") if c]
    down_tiles = [t for t in arg.get("--down", ",".join(DOWN_TILES)).split(",") if t]
    rounds = int(arg.get("--rounds", "3"))
    iters = int(arg.get("--iters", "12"))
    cold_iters = int(arg.get("--cold-iters", "8"))

    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    info = {"gpu": props.name, "sms": props.multi_processor_count, "torch": torch.__version__,
            "ld_preload": os.environ.get("LD_PRELOAD", ""), "configs": cfgs, "down_tiles": down_tiles}
    torch.ones(1, device=dev) @ torch.ones(1, 1, device=dev)
    try:
        import ctypes
        lib = [p for p in open("/proc/self/maps").read().split() if "libcublasLt.so" in p]
        info["cublasLt"] = ctypes.CDLL(lib[0]).cublasLtGetVersion() if lib else None
    except Exception as e:  # noqa: BLE001
        info["cublasLt"] = repr(e)[:100]
    torch.backends.cuda.matmul.allow_tf32 = False

    sys.path.insert(0, os.path.join(HERE, "cute_gemm"))
    import inspect

    import cutlass
    import cutlass.cute as cute
    import cutlass.torch as cutlass_torch
    import cutlass.utils as cu
    from cutlass.cute.runtime import from_dlpack
    import dense_gemm as DG
    import fused_gemm as FG
    info["cutlass"] = getattr(cutlass, "__version__", None)
    try:
        info["sched_params_sig"] = str(inspect.signature(cu.PersistentTileSchedulerParams.__init__))
    except Exception as e:  # noqa: BLE001
        info["sched_params_sig"] = repr(e)[:200]
    print(json.dumps(info), flush=True)
    cstream = cutlass_torch.current_stream()
    try:
        max_active = cutlass.utils.HardwareInfo().get_max_active_clusters(1)
    except Exception:  # noqa: BLE001
        max_active = props.multi_processor_count

    def ct(t, rows, cols):
        return from_dlpack(t.as_strided((rows, cols, 1), (t.stride(0), 1, rows * t.stride(0))),
                           assumed_align=16).mark_layout_dynamic(leading_dim=1)

    torch.manual_seed(0)
    w = (torch.randn(2 * I, K, device=dev, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    w_il = FG.interleave(w)
    wd = (torch.randn(K, I, device=dev, dtype=torch.float32) * 0.01).to(torch.bfloat16)
    gelu_mul = torch.compile(lambda y: F.gelu(y[:, :I], approximate="tanh") * y[:, I:], dynamic=False)
    scrub = torch.empty(384 * 1024**2 // 4, device=dev, dtype=torch.float32)

    # compile every fused config once (dynamic layouts) and every dense down tile once
    xs = torch.randn(512, K, device=dev, dtype=torch.bfloat16)
    os_ = torch.empty(512, I, device=dev, dtype=torch.bfloat16)
    fns: dict = {}
    compiles = []
    for name in cfgs:
        t0 = time.time()
        buf = io.StringIO()
        try:
            kern = FG.Sm120FusedMlpKernel(cutlass.Float32, **parse_cfg(name))
            with contextlib.redirect_stdout(buf):
                fns[name] = cute.compile(kern, ct(xs, 512, K), ct(w_il, 2 * I, K), ct(os_, 512, I), max_active, cstream)
            compiles.append({"cfg": name, "s": round(time.time() - t0, 1), "printed": buf.getvalue().strip()[-80:]})
        except (Exception, SystemExit) as e:  # noqa: BLE001
            compiles.append({"cfg": name, "error": (type(e).__name__ + ": " + str(e))[-800:]})
        print(json.dumps(compiles[-1]), flush=True)
    dfns: dict = {}
    a_s = torch.randn(512, I, device=dev, dtype=torch.bfloat16)
    c_s = torch.empty(512, K, device=dev, dtype=torch.bfloat16)
    for t in down_tiles:
        t0 = time.time()
        buf = io.StringIO()
        try:
            kern = DG.Sm120GemmKernel(cutlass.Float32, tuple(int(v) for v in t[1:].split("x")), 4)
            with contextlib.redirect_stdout(buf):
                dfns["down_cute_" + t] = cute.compile(kern, ct(a_s, 512, I), ct(wd, K, I), ct(c_s, 512, K), max_active, cstream)
            compiles.append({"down": t, "s": round(time.time() - t0, 1), "printed": buf.getvalue().strip()[-80:]})
        except (Exception, SystemExit) as e:  # noqa: BLE001
            compiles.append({"down": t, "error": (type(e).__name__ + ": " + str(e))[-800:]})
        print(json.dumps(compiles[-1]), flush=True)
    del xs, os_, a_s, c_s

    ev = lambda: torch.cuda.Event(enable_timing=True)  # noqa: E731

    def hot(fn):
        s, e = ev(), ev()
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters

    def cold(fn):
        ts = []
        for _ in range(cold_iters):
            scrub.fill_(1.0)
            s, e = ev(), ev()
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        return statistics.median(ts)

    rows = []
    for m in ms:
        x = torch.randn(m, K, device=dev, dtype=torch.bfloat16)
        ref = x.float() @ w.float().t()
        ref = F.gelu(ref[:, :I], approximate="tanh") * ref[:, I:]
        y = torch.empty(m, 2 * I, device=dev, dtype=torch.bfloat16)
        base_out = gelu_mul(F.linear(x, w))
        act = base_out.clone()
        yd = torch.empty(m, K, device=dev, dtype=torch.bfloat16)
        ref_d = act.float() @ wd.float().t()
        cur = "t128x256x64" if m >= BIG_TILE_M else "t128x128x64"
        kfns = {"cublas+gelu": lambda: gelu_mul(torch.mm(x, w.t(), out=y)),
                "cublas_gemm": lambda: torch.mm(x, w.t(), out=y),
                "gelu_mul": lambda: gelu_mul(y),
                "down_cublas": lambda: torch.mm(act, wd.t(), out=yd)}
        d0 = (base_out.float() - ref).abs()
        num = {"cublas+gelu": {"max_abs_err": d0.max().item(), "mean_abs_err": d0.mean().item()}}
        dd = (torch.mm(act, wd.t()).float() - ref_d).abs()
        num["down_cublas"] = {"max_abs_err": dd.max().item(), "mean_abs_err": dd.mean().item()}
        ca, cb = ct(x, m, K), ct(w_il, 2 * I, K)
        outs = {}
        for name, fn in fns.items():
            out = torch.full((m, I), float("nan"), device=dev, dtype=torch.bfloat16)
            co = ct(out, m, I)
            try:
                fn(ca, cb, co, cstream)
                torch.cuda.synchronize()
                if name.endswith("_eg"):
                    num[name] = {"diagnostic": "stores BF16(gate)"}
                else:
                    if not torch.isfinite(out).all():
                        raise RuntimeError(f"non-finite: {int((~torch.isfinite(out)).sum())}")
                    d = (out.float() - ref).abs()
                    num[name] = {"max_abs_err": d.max().item(), "mean_abs_err": d.mean().item(),
                                 "max_abs_vs_cublas": (out.float() - base_out.float()).abs().max().item()}
                    outs[name] = out
                kfns[name] = (lambda fn=fn, co=co: fn(ca, cb, co, cstream))
            except Exception as e:  # noqa: BLE001
                num[name] = {"error": repr(e)[:400]}
        if cur in outs:
            for name, out in outs.items():
                num[name]["n_diff_vs_served"] = int((out != outs[cur]).sum())
        ad, cd = ct(act, m, I), ct(wd, K, I)
        for name, fn in dfns.items():
            out = torch.full((m, K), float("nan"), device=dev, dtype=torch.bfloat16)
            co = ct(out, m, K)
            try:
                fn(ad, cd, co, cstream)
                torch.cuda.synchronize()
                d = (out.float() - ref_d).abs()
                num[name] = {"max_abs_err": d.max().item(), "mean_abs_err": d.mean().item()}
                if not torch.isfinite(out).all():
                    raise RuntimeError("non-finite")
                kfns[name] = (lambda fn=fn, co=co: fn(ad, cd, co, cstream))
            except Exception as e:  # noqa: BLE001
                num[name] = {"error": repr(e)[:400]}
        del outs
        for fn in kfns.values():   # warm
            fn()
        torch.cuda.synchronize()
        th: dict = {k: [] for k in kfns}
        tc: dict = {k: [] for k in kfns}
        for _ in range(rounds):
            for k_, fn in kfns.items():
                th[k_].append(hot(fn))
            for k_, fn in kfns.items():
                tc[k_].append(cold(fn))
        fl_gu = 2 * m * 2 * I * K
        fl_d = 2 * m * I * K
        base_h = statistics.median(th["cublas+gelu"])
        cur_h = statistics.median(th.get(cur, [float("nan")]))
        for k_ in kfns:
            h, c = statistics.median(th[k_]), statistics.median(tc[k_])
            fl = fl_d if k_.startswith("down") else fl_gu
            r = {"M": m, "kernel": k_, "hot_ms": round(h, 5), "cold_ms": round(c, 5),
                 "hot_tflops": round(fl / h / 1e9, 1), "cold_tflops": round(fl / c / 1e9, 1),
                 "hot_spread": round((max(th[k_]) - min(th[k_])) / h, 4)}
            if not k_.startswith("down") and k_ != "gelu_mul":
                r["speedup_vs_cublas_gelu"] = round(base_h / h, 4)
                r["speedup_vs_served"] = round(cur_h / h, 4)
            r.update(num.get(k_, {}))
            rows.append(r)
            print(json.dumps(r), flush=True)
        with open(os.path.join(OUT, "fused_mlp_tile_sweep.json"), "w") as f:
            json.dump({"info": info, "compiles": compiles, "rows": rows}, f, indent=1)
        del x, ref, y, base_out, act, yd, ref_d
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
