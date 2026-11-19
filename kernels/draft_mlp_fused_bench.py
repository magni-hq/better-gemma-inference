"""Kernel lab: fused W8A16 draft MLP (kernels/draft_mlp_fused.py) vs the current unfused W8A16 sequence.

Run on Modal inside the pinned vLLM image:
    g4bench modal script --path kernels/draft_mlp_fused_bench.py --execute [-- --iters 20 --no-sweep]
Writes $G4_OUT_DIR/draft_mlp_fused_bench.json and prints one JSON line per result. Every draft layer of
google/gemma-4-12B-it-assistant has the same MLP (x [M, 1024], gate_up [16384, 1024], down [1024, 8192], GELU tanh),
so one shape is timed and the per-pass sums are x 4 layers. For M in {1, 4, 8, 16, 32}:
  unfused       torch.ops.g4w8a16.linear gate_up -> vLLM gelu_tanh_and_mul -> g4w8a16.linear down (3 launches; what
                G4_DRAFT_FP8=w8a16 runs today)
  unfused_norm  the same preceded by vLLM's rms_norm on x (what an RMSNorm prologue fold could remove; info only, the
                patch does not fold it)
  gate_up_only  the unfused gate_up launch alone; fused_k1 = the fused gate_up + GELU*up kernel alone
  fused         torch.ops.g4w8a16.mlp, mode "two" (2 launches)
  single        torch.ops.g4w8a16.mlp, mode "single" (1 launch; relies on in-order block dispatch)
  sweep         mode "two" with every gate_up config in SWEEP (raw launch; ``--no-sweep`` skips)
Timing as in w8a16_gemv_bench.py: one CUDA graph of back-to-back calls cycling a ring of weight copies > 512 MB (cold:
weights from DRAM, as in a draft pass) and the same graph on one copy (hot: L2-resident); us per call. Errors: rel
Frobenius / max vs the fp32 reference on the dequantized FP8 weights (no intermediate rounding), and fused vs
unfused (the load-time check in mtp_draft_fp8 requires <= 0.01). Fused outputs are checked for determinism.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


K8 = _load("g4_w8a16_gemv", "w8a16_gemv.py")
FM = _load("g4_draft_mlp_fused", "draft_mlp_fused.py")

HIDDEN, INTER, LAYERS, EPS = 1024, 8192, 4, 1e-6
MS = [1, 4, 8, 16, 32]
COLD_BYTES = 512 * 1024**2
FP8_MAX = 448.0
# Extra gate_up configs for mode "two" (name -> (kind, BLOCK_M, BLOCK_N, BLOCK_K, warps, stages)); added to
# FM.FUSED_CONFIGS. BLOCK_N counts intermediate columns (2 x BLOCK_N weight rows per program).
SWEEP = {
    "gemv_m1_n16_k256": ("gemv", 1, 16, 256, 4, 1),
    "gemv_m1_n8_k128": ("gemv", 1, 8, 128, 4, 1),
    "gemv_m1_n4_k512": ("gemv", 1, 4, 512, 4, 1),
    "gemv_m1_n8_k256_w8": ("gemv", 1, 8, 256, 8, 1),
    "dot_m16_n32_k128": ("dot", 16, 32, 128, 4, 3),
    "dot_m16_n16_k256": ("dot", 16, 16, 256, 4, 3),
    "dot_m16_n16_k128_w8": ("dot", 16, 16, 128, 8, 4),
    "dot_m32_n32_k128": ("dot", 32, 32, 128, 4, 3),
}


def bench(fn, iters: int, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters  # ms


def graph_us(calls, iters: int) -> float:
    """One CUDA graph replaying ``calls`` back to back; returns us per call."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for c in calls:
            c()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for c in calls:
            c()
    t = bench(g.replay, iters)
    del g
    return 1e3 * t / len(calls)


def quantize(w):
    """Same math as mtp_draft_fp8.quantize_weight: per-output-channel e4m3fn, scale amax/448 (floor 1/(448*512))."""
    wf = w.float()
    s = (wf.abs().amax(1, keepdim=True) / FP8_MAX).clamp_min(1.0 / (FP8_MAX * 512.0))
    return (wf / s).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).contiguous(), s.contiguous()


def errs(got, ref) -> dict:
    d = (got.float() - ref).abs()
    return {"rel_fro_err": float((got.float() - ref).norm() / ref.norm().clamp_min(1e-12)),
            "rel_max_err": float(d.max() / ref.abs().max().clamp_min(1e-12))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=20, help="graph replays per measurement")
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--no-single", action="store_true", help="skip mode 'single' (in-order dispatch assumption)")
    args = ap.parse_args()
    out_dir = os.environ.get("G4_OUT_DIR", ".")
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    sms = props.multi_processor_count
    info = {"gpu": props.name, "sm": f"{props.major}.{props.minor}", "sms": sms, "torch": torch.__version__,
            "cuda": torch.version.cuda, "triton_err": FM.TRITON_ERR, "fused_configs": dict(FM.FUSED_CONFIGS),
            "sweep": SWEEP, "cold_bytes": COLD_BYTES}
    rms = None
    try:
        import triton
        info["triton"] = triton.__version__
    except Exception:  # noqa: BLE001
        pass
    try:
        import vllm
        from vllm import _custom_ops as ops  # noqa: F401  (loads torch.ops._C: gelu_tanh_and_mul, rms_norm)
        info["vllm"] = vllm.__version__
        rms = torch.ops._C.rms_norm
    except Exception as e:  # noqa: BLE001
        info["vllm_err"] = repr(e)[:300]
    FM.gelu_tanh_and_mul(torch.zeros(1, 32, device=dev, dtype=torch.bfloat16))  # resolves the op once
    info["gelu_op"] = "vllm" if FM._GELU_OP[0] is not None else "torch"
    print(json.dumps(info, default=str), flush=True)
    FM.FUSED_CONFIGS.update(SWEEP)
    sweep_names = [] if args.no_sweep else list(SWEEP)
    FM.ensure_workspace(dev, INTER, HIDDEN, HIDDEN, configs=[None] + sweep_names)
    K8.ensure_workspace(dev, [(2 * INTER, HIDDEN), (HIDDEN, INTER)])
    lin, mlp = K8.get_op(), FM.get_op()
    torch.manual_seed(0)
    wgu = torch.randn(2 * INTER, HIDDEN, device=dev, dtype=torch.bfloat16) * 0.02
    wd = torch.randn(HIDDEN, INTER, device=dev, dtype=torch.bfloat16) * 0.02
    wgu[:, :7] *= 20  # per-channel outliers, as in the unit tests
    wd[:, :7] *= 20
    qgu, sgu = quantize(wgu)
    qd, sd = quantize(wd)
    norm_w = (1.0 + 0.1 * torch.randn(HIDDEN, device=dev)).to(torch.bfloat16)
    fp8_bytes = qgu.numel() + qd.numel() + 4 * (sgu.numel() + sd.numel())
    nring = max(2, -(-COLD_BYTES // fp8_bytes))
    ring = [(qgu.clone(), qd.clone()) for _ in range(nring)]
    empty = torch.empty(0, device=dev, dtype=torch.bfloat16)
    rows = []

    for m in MS:
        x = torch.randn(m, HIDDEN, device=dev, dtype=torch.bfloat16)
        ref = FM.reference(x, qgu, sgu, qd, sd)
        row = {"M": m, "plan_two": FM.plan(m, INTER, HIDDEN, HIDDEN, sms, "two"),
               "fp8_weight_bytes": fp8_bytes, "ring": nring}
        try:
            row["plan_single"] = FM.plan(m, INTER, HIDDEN, HIDDEN, sms, "single")
        except ValueError as e:
            row["plan_single"] = repr(e)

        def unfused(a, b, xx=x):
            return lin(FM.gelu_tanh_and_mul(lin(xx, a, sgu)), b, sd)

        def unfused_norm(a, b):
            xn = torch.empty_like(x)
            if rms is not None:
                rms(xn, x, norm_w, EPS)
            else:
                xn = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + EPS) * norm_w.float()).to(x.dtype)
            return unfused(a, b, xn)

        def fused(a, b, single=0):
            return mlp(x, a, sgu, b, sd, empty, empty, 64, 0, single)

        variants = {
            "unfused": (lambda a, b: unfused(a, b), unfused),
            "unfused_norm": (unfused_norm, None),
            "gate_up_only": (lambda a, b: lin(x, a, sgu), None),
            "fused_k1": (lambda a, b: FM.launch_gate_up_gelu(x, a, sgu), None),
            "fused": (fused, fused),
        }
        if not args.no_single and not isinstance(row["plan_single"], str):
            variants["single"] = (lambda a, b: fused(a, b, 1), lambda a, b: fused(a, b, 1))
        outs = {}
        for name, (fn, check) in variants.items():
            try:
                if check is not None:
                    got = check(qgu, qd)
                    torch.cuda.synchronize()
                    outs[name] = got
                    row.update({f"{name}_{k}": v for k, v in errs(got, ref).items()})
                    if name != "unfused":
                        again = check(qgu, qd)
                        row[f"{name}_deterministic"] = bool(torch.equal(got, again))
                tc = graph_us([lambda a=a, b=b: fn(a, b) for a, b in ring], args.iters)
                th = graph_us([lambda: fn(qgu, qd)] * nring, args.iters)
                row[f"{name}_us"], row[f"{name}_hot_us"] = round(tc, 3), round(th, 3)
            except Exception as e:  # noqa: BLE001
                row[f"{name}_error"] = repr(e)[:300]
        for name in ("fused", "single"):
            if name in outs and "unfused" in outs:
                row[f"{name}_vs_unfused_rel"] = errs(outs[name], outs["unfused"].float())["rel_fro_err"]
            if f"{name}_us" in row and "unfused_us" in row:
                row[f"{name}_saving_us"] = round(row["unfused_us"] - row[f"{name}_us"], 3)
                row[f"{name}_hot_saving_us"] = round(row["unfused_hot_us"] - row[f"{name}_hot_us"], 3)
        sweep = {}
        for cname in sweep_names:
            kind, bm = SWEEP[cname][:2]
            if (bm == 1 and m > 1) or (bm > 1 and m == 1) or (bm > 16 and m < bm // 2):
                continue
            try:
                g = FM.launch_mlp(x, qgu, sgu, qd, sd, "two", cname)
                e = errs(g, ref)["rel_fro_err"]
                tc = graph_us([lambda a=a, b=b: FM.launch_mlp(x, a, sgu, b, sd, "two", cname) for a, b in ring],
                              args.iters)
                sweep[cname] = {"us": round(tc, 3), "rel_fro_err": e,
                                "split": FM.plan_gate_up(m, INTER, HIDDEN, sms, cname)["split"]}
            except Exception as ex:  # noqa: BLE001
                sweep[cname] = {"error": repr(ex)[:200]}
        if sweep:
            row["sweep"] = sweep
            ok = {c: v["us"] for c, v in sweep.items() if "us" in v}
            if ok:
                row["sweep_best"] = min(ok, key=ok.get)
                row["sweep_best_us"] = ok[row["sweep_best"]]
        rows.append(row)
        print(json.dumps(row, default=str), flush=True)

    per_pass = []
    for r in rows:
        rec = {"M": r["M"]}
        for k in ("unfused", "unfused_norm", "fused", "single", "sweep_best"):
            for suf in ("_us", "_hot_us"):
                if k + suf in r:
                    rec[k + suf.replace("_us", "_pass_us")] = round(LAYERS * r[k + suf], 2)
        for k in ("fused", "single", "sweep_best"):
            if f"{k}_pass_us" in rec and "unfused_pass_us" in rec:
                rec[f"{k}_pass_saving_us"] = round(rec["unfused_pass_us"] - rec[f"{k}_pass_us"], 2)
        per_pass.append(rec)
        print(json.dumps({"per_pass": rec}), flush=True)
    info["per_pass"] = per_pass
    with open(os.path.join(out_dir, "draft_mlp_fused_bench.json"), "w") as f:
        json.dump({"info": info, "rows": rows}, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
