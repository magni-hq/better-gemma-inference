"""Kernel lab: fused gate_up + GELU_tanh*mul (kernels/fused_mlp.py) vs cuBLAS gate_up + Inductor gelu_mul.

Run on Modal inside the pinned vLLM image:  g4bench modal script --path kernels/fused_mlp_bench.py --execute [-- opts]
  --m=512,858,1024,...   M list (default 512,858,1024,2048,4096,8192)
  --cfg=name,name        only these kernel configs (Cfg.name); default fused_mlp.CONFIGS
  --cute=t128x128x64,..  CuTe DSL fused kernels (kernels/cute_gemm/fused_gemm.py, interleaved weight); --cute= for none
  --stock                skip the cuBLAS 13.10 side-install (serving uses 13.10 via G4_CUBLAS, so it is the default)
The parent pip-installs nvidia-cublas 13.10.0.20 into /tmp and re-runs itself with it preloaded (as
kernels/cublas_upgrade_bench.py / the experimental image's G4_CUBLAS=13.10). Baseline = F.linear(x, W) [M, 30720] then
torch.compile'd ``F.gelu(y[:, :I], approximate="tanh") * y[:, I:]`` (the kernel the serving trace shows). Timing: CUDA
events, rounds interleaved over {baseline, configs}, median of rounds. Numerics: max/mean abs error vs an fp32
reference (fp32 GEMM, fp32 activation) for the baseline and every config, plus max |fused - baseline|.
Writes $G4_OUT_DIR/fused_mlp_bench.json after every M.
"""

from __future__ import annotations

import glob
import json
import os
import statistics
import subprocess
import sys
import time

OUT = os.environ.get("G4_OUT_DIR", ".")
CUBLAS = "13.10.0.20"


def reexec_with_cublas(script: str | None = None) -> int:
    target = "/tmp/newcublas"
    pip = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--quiet", "--target", target,
                          f"nvidia-cublas=={CUBLAS}"], capture_output=True, text=True)
    libs = sorted(glob.glob(f"{target}/nvidia/cu*/lib/libcublas*.so*") + glob.glob(f"{target}/nvidia/cublas/lib/libcublas*.so*"))
    lt = [x for x in libs if "libcublasLt.so" in x]
    blas = [x for x in libs if "libcublas.so" in x]
    print(json.dumps({"pip_rc": pip.returncode, "pip_err": pip.stderr[-400:], "libs": libs}), flush=True)
    env = dict(os.environ, G4_FMLP_CHILD="1")
    if pip.returncode == 0 and lt and blas:
        env["LD_PRELOAD"] = f"{lt[0]}:{blas[0]}"
        env["LD_LIBRARY_PATH"] = f"{os.path.dirname(lt[0])}:{os.environ.get('LD_LIBRARY_PATH', '')}"
    return subprocess.run([sys.executable, script or os.path.abspath(__file__), *sys.argv[1:]], env=env).returncode


def main() -> int:
    if "--stock" not in sys.argv and not os.environ.get("G4_FMLP_CHILD"):
        return reexec_with_cublas()
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fused_mlp as FM

    arg = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in sys.argv[1:] if "=" in a}
    ms = [int(x) for x in arg.get("--m", "512,858,1024,2048,4096,8192").split(",")]
    cfgs = FM.CONFIGS
    if "--cfg" in arg:
        want = arg["--cfg"].split(",")
        cfgs = [c for c in FM.CONFIGS if c.name in want]
    rounds = int(arg.get("--rounds", "3"))
    budget = float(os.environ.get("G4_FMLP_BUDGET_S", "480"))
    t_start = time.time()

    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    info = {"gpu": props.name, "sms": props.multi_processor_count, "torch": torch.__version__,
            "triton": getattr(FM.triton, "__version__", None), "triton_err": FM.TRITON_ERR,
            "ld_preload": os.environ.get("LD_PRELOAD", "")}
    torch.ones(1, device=dev) @ torch.ones(1, 1, device=dev)
    try:
        import ctypes
        lib = [p for p in open("/proc/self/maps").read().split() if "libcublasLt.so" in p]
        info["cublasLt"] = ctypes.CDLL(lib[0]).cublasLtGetVersion() if lib else None
    except Exception as e:  # noqa: BLE001
        info["cublasLt"] = repr(e)[:100]
    print(json.dumps(info), flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    num_sms = props.multi_processor_count

    K, I = 3840, 15360
    torch.manual_seed(0)
    w = (torch.randn(2 * I, K, device=dev, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    gelu_mul = torch.compile(lambda y: F.gelu(y[:, :I], approximate="tanh") * y[:, I:], dynamic=False)

    def bench(fn, iters):
        fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters

    # CuTe DSL fused kernels: compiled once per tile (dynamic layouts), weight interleaved once.
    cute_fns: dict = {}
    cute_tiles = [t for t in arg.get("--cute", "t128x128x64,t128x128x32,t256x128x32,t64x128x64,t128x256x64").split(",") if t]
    w_il = None
    if cute_tiles:
        try:
            import contextlib
            import io
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "cute_gemm"))
            import cutlass
            import cutlass.cute as cute
            import cutlass.torch as cutlass_torch
            from cutlass.cute.runtime import from_dlpack
            import fused_gemm as FG
            cstream = cutlass_torch.current_stream()
            try:
                max_active = cutlass.utils.HardwareInfo().get_max_active_clusters(1)
            except Exception:  # noqa: BLE001
                max_active = num_sms
            w_il = FG.interleave(w)

            def ct(t, rows, cols):
                return from_dlpack(t.as_strided((rows, cols, 1), (t.stride(0), 1, rows * t.stride(0))),
                                   assumed_align=16).mark_layout_dynamic(leading_dim=1)

            xs = torch.randn(1024, K, device=dev, dtype=torch.bfloat16)
            os_ = torch.empty(1024, I, device=dev, dtype=torch.bfloat16)
            for t in cute_tiles:
                t0 = time.time()
                buf = io.StringIO()
                try:
                    tile = tuple(int(v) for v in t[1:].split("x"))
                    kern = FG.Sm120FusedMlpKernel(cutlass.Float32, tile)
                    with contextlib.redirect_stdout(buf):
                        fn = cute.compile(kern, ct(xs, 1024, K), ct(w_il, 2 * I, K), ct(os_, 1024, I), max_active, cstream)
                    cute_fns["cute_" + t] = fn
                    print(json.dumps({"cute": t, "compile_s": round(time.time() - t0, 1), "printed": buf.getvalue()[-120:]}), flush=True)
                except (Exception, SystemExit) as e:  # noqa: BLE001
                    print(json.dumps({"cute": t, "error": (type(e).__name__ + ": " + str(e))[-1500:],
                                      "printed": buf.getvalue()[-300:]}), flush=True)
            del xs, os_
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"cute_setup_error": repr(e)[-1500:]}), flush=True)
    info["cute_compiled"] = sorted(cute_fns)

    rows = []
    bad: set[str] = set()
    for m in ms:
        if time.time() - t_start > budget:
            print(json.dumps({"stop": "budget", "M": m}), flush=True)
            break
        x = torch.randn(m, K, device=dev, dtype=torch.bfloat16)
        ref = x.float() @ w.float().t()
        ref = F.gelu(ref[:, :I], approximate="tanh") * ref[:, I:]
        y = torch.empty(m, 2 * I, device=dev, dtype=torch.bfloat16)
        base_out = gelu_mul(F.linear(x, w))
        fns = {"cublas+gelu": lambda: gelu_mul(torch.mm(x, w.t(), out=y)),
               "cublas_gemm": lambda: torch.mm(x, w.t(), out=y),
               "gelu_mul": lambda: gelu_mul(y)}
        errs = {"cublas+gelu": ((base_out.float() - ref).abs().max().item(), (base_out.float() - ref).abs().mean().item(), 0.0)}
        for c in cfgs:
            if c.name in bad:
                continue
            out = torch.full((m, I), float("nan"), device=dev, dtype=torch.bfloat16)
            try:
                t0 = time.time()
                FM.launch(x, w, out, c, num_sms)
                torch.cuda.synchronize()
                d = (out.float() - ref).abs()
                errs[c.name] = (d.max().item(), d.mean().item(), (out.float() - base_out.float()).abs().max().item())
                if not torch.isfinite(out).all():
                    raise RuntimeError("non-finite output")
                fns[c.name] = (lambda c=c, out=out: FM.launch(x, w, out, c, num_sms))
                if m == ms[0]:
                    print(json.dumps({"cfg": c.name, "compile_s": round(time.time() - t0, 1)}), flush=True)
            except Exception as e:  # noqa: BLE001
                bad.add(c.name)
                print(json.dumps({"cfg": c.name, "M": m, "error": repr(e)[:400]}), flush=True)
        if cute_fns:
            ca, cb = ct(x, m, K), ct(w_il, 2 * I, K)
            for name, fn in cute_fns.items():
                if name in bad:
                    continue
                out = torch.full((m, I), float("nan"), device=dev, dtype=torch.bfloat16)
                co = ct(out, m, I)
                try:
                    fn(ca, cb, co, cstream)
                    torch.cuda.synchronize()
                    d = (out.float() - ref).abs()
                    errs[name] = (d.max().item(), d.mean().item(), (out.float() - base_out.float()).abs().max().item())
                    if not torch.isfinite(out).all():
                        raise RuntimeError(f"non-finite output: {int((~torch.isfinite(out)).sum())} elems")
                    fns[name] = (lambda fn=fn, co=co: fn(ca, cb, co, cstream))
                except Exception as e:  # noqa: BLE001
                    bad.add(name)
                    print(json.dumps({"cfg": name, "M": m, "error": repr(e)[:400], "err": errs.get(name)}), flush=True)
            if m == ms[0] and cute_fns:  # host cost of wrapping torch tensors per call (serving would pay it)
                name0 = next(iter(cute_fns))
                out0 = torch.empty(m, I, device=dev, dtype=torch.bfloat16)
                t0 = time.perf_counter()
                for _ in range(50):
                    ct(x, m, K), ct(out0, m, I)
                info["cute_wrap_us_per_call"] = round((time.perf_counter() - t0) / 50 * 1e6, 1)
        iters = max(5, int(40 * 1024 / max(m, 1024)) + 5)
        times: dict[str, list[float]] = {k: [] for k in fns}
        for _ in range(rounds):
            for k, fn in fns.items():
                times[k].append(bench(fn, iters))
        flops = 2 * m * 2 * I * K
        base_ms = statistics.median(times["cublas+gelu"])
        for k, ts in times.items():
            t = statistics.median(ts)
            r = {"M": m, "kernel": k, "ms": round(t, 5), "tflops": round(flops / t / 1e9, 1),
                 "speedup_vs_base": round(base_ms / t, 4)}
            if k in errs:
                r.update(max_abs_err=errs[k][0], mean_abs_err=errs[k][1], max_abs_vs_base=errs[k][2])
            rows.append(r)
        best = sorted((r for r in rows if r["M"] == m), key=lambda r: r["ms"])
        for r in best[:4] + [r for r in best if r["kernel"] in ("cublas+gelu", "cublas_gemm", "gelu_mul")]:
            print(json.dumps(r), flush=True)
        with open(os.path.join(OUT, "fused_mlp_bench.json"), "w") as f:
            json.dump({"info": info, "rows": rows}, f, indent=1)
        del x, ref, y, base_out
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
