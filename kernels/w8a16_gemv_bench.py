"""Kernel lab: W8A16 Triton GEMM (kernels/w8a16_gemv.py) vs BF16 cuBLAS vs FP8xFP8 CUTLASS at the MTP draft's shapes.

Run on Modal inside the pinned vLLM image:
    g4bench modal script --path kernels/w8a16_gemv_bench.py --execute [-- --iters 20 --no-sweep]
Writes $G4_OUT_DIR/w8a16_gemv_bench.json and prints one JSON line per result. For every draft linear shape [N, K]
and M in {1, 4, 8, 16, 32} (plus 64 for the default config):
  cublas   torch.nn.functional.linear on BF16 weights (what the BF16 draft runs)
  cutlass  vllm scaled_fp8_quant(x, per-token) + cutlass_scaled_mm on FP8 [K, N] col-major weights (the patch's
           G4_DRAFT_FP8=1 path: two launches)
  w8a16    the Triton kernel through torch.ops.g4w8a16.linear (default M-bucket config; one launch)
  sweep    w8a16 with every config in SWEEP (raw launch), to retune the M-bucket table (``--no-sweep`` skips)
Timing: CUDA graph of back-to-back calls cycling a ring of weight copies > 512 MB (cold: weights come from DRAM, as
in a draft pass) and the same graph on one copy (hot: L2-resident). Reported per call: us, effective GB/s on weight
bytes (BF16 2NK; FP8 NK + 4N), and max abs / relative error vs an fp32 reference on the dequantized FP8 weights
(cutlass also quantizes activations, so its error is larger by design). Per draft pass: sum over the 18 linears.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("g4_w8a16_gemv", HERE / "w8a16_gemv.py")
K8 = importlib.util.module_from_spec(_spec)
sys.modules["g4_w8a16_gemv"] = K8
_spec.loader.exec_module(K8)

# (name, N, K, count per draft pass) - google/gemma-4-12B-it-assistant, 18 linears (mtp_draft_fp8 docstring)
SHAPES = [
    ("pre_projection", 1024, 7680, 1),
    ("post_projection", 3840, 1024, 1),
    ("q_proj.sliding", 4096, 1024, 3),
    ("q_proj.full", 8192, 1024, 1),
    ("o_proj.sliding", 1024, 4096, 3),
    ("o_proj.full", 1024, 8192, 1),
    ("gate_up_proj", 16384, 1024, 4),
    ("down_proj", 1024, 8192, 4),
]
MS = [1, 4, 8, 16, 32, 64]
COLD_BYTES = 512 * 1024**2
FP8_MAX = 448.0
# Extra configs swept per M (name -> (kind, BLOCK_M, BLOCK_N, BLOCK_K, warps, stages)); added to K8.CONFIGS.
SWEEP = {
    "gemv_m1_n32_k128": ("gemv", 1, 32, 128, 4, 1),
    "gemv_m1_n8_k512": ("gemv", 1, 8, 512, 4, 1),
    "gemv_m1_n16_k256_w2": ("gemv", 1, 16, 256, 2, 1),
    "gemv_m4_n16_k128": ("gemv", 4, 16, 128, 4, 1),
    "gemv_m8_n8_k128": ("gemv", 8, 8, 128, 4, 1),
    "dot_m16_n16_k256": ("dot", 16, 16, 256, 4, 3),
    "dot_m16_n64_k128": ("dot", 16, 64, 128, 4, 4),
    "dot_m16_n32_k128_w8": ("dot", 16, 32, 128, 8, 4),
    "dot_m32_n64_k128": ("dot", 32, 64, 128, 4, 3),
    "dot_m64_n32_k128": ("dot", 64, 32, 128, 4, 3),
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
    return {"max_abs_err": float(d.max()), "rel_max_err": float(d.max() / ref.abs().max().clamp_min(1e-12)),
            "rel_fro_err": float((got.float() - ref).norm() / ref.norm().clamp_min(1e-12))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=20, help="graph replays per measurement")
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--no-cutlass", action="store_true")
    args = ap.parse_args()
    out_dir = os.environ.get("G4_OUT_DIR", ".")
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    info = {"gpu": props.name, "sm": f"{props.major}.{props.minor}", "sms": props.multi_processor_count,
            "torch": torch.__version__, "cuda": torch.version.cuda, "triton_err": K8.TRITON_ERR,
            "configs": K8.CONFIGS, "sweep": SWEEP, "cold_bytes": COLD_BYTES}
    try:
        import triton
        info["triton"] = triton.__version__
    except Exception:  # noqa: BLE001
        pass
    ops = None
    if not args.no_cutlass:
        try:
            import vllm
            from vllm import _custom_ops as ops
            info["vllm"] = vllm.__version__
            info["cutlass_fp8_supported"] = bool(ops.cutlass_scaled_mm_supports_fp8(props.major * 10 + props.minor))
        except Exception as e:  # noqa: BLE001
            info["cutlass_err"] = repr(e)[:300]
            ops = None
    print(json.dumps(info, default=str), flush=True)
    K8.CONFIGS.update(SWEEP)
    sweep_names = [] if args.no_sweep else list(K8.CONFIGS)
    K8.ensure_workspace(dev, [(n, k) for _, n, k, _ in SHAPES], configs=[None] + sweep_names)
    op = K8.get_op()
    torch.manual_seed(0)
    rows = []

    for name, n, k, count in SHAPES:
        w = torch.randn(n, k, device=dev, dtype=torch.bfloat16) * 0.02
        w[:, :7] *= 20  # per-channel outliers, as in the unit tests
        q, s = quantize(w)
        deq = q.float() * s
        s_flat = s.reshape(-1).contiguous()
        bf16_bytes, fp8_bytes = 2 * n * k, n * k + 4 * n
        nb = max(2, -(-COLD_BYTES // bf16_bytes))
        n8 = max(2, -(-COLD_BYTES // fp8_bytes))
        ws_bf16 = [w.clone() for _ in range(nb)]
        qs = [q.clone() for _ in range(n8)]
        qts = [qq.t() for qq in qs]  # FP8 [K, N] column-major views (cutlass operand)
        for m in MS:
            x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
            ref = x.float() @ deq.t()
            row = {"shape": name, "N": n, "K": k, "M": m, "count": count,
                   "plan": {kk: v for kk, v in K8.plan(m, n, k, props.multi_processor_count).items()
                            if kk in ("config", "BLOCK_K", "grid", "split", "kb_per_split")}}

            def timed(prefix, cold_calls, hot_call, nbytes):
                try:
                    tc = graph_us(cold_calls, args.iters)
                    th = graph_us([hot_call] * len(cold_calls), args.iters)
                    row[f"{prefix}_us"], row[f"{prefix}_hot_us"] = round(tc, 3), round(th, 3)
                    row[f"{prefix}_gbs"] = round(nbytes / tc / 1e3, 1)
                except Exception as e:  # noqa: BLE001
                    row[f"{prefix}_error"] = repr(e)[:300]

            timed("cublas", [lambda ww=ww: F.linear(x, ww) for ww in ws_bf16], lambda: F.linear(x, w), bf16_bytes)
            row.update({f"cublas_{kk}": v for kk, v in errs(F.linear(x, w), ref).items()})
            if ops is not None:
                def cut(qt):
                    xq, xs = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
                    return ops.cutlass_scaled_mm(xq, qt, xs, s, out_dtype=torch.bfloat16)
                try:
                    row.update({f"cutlass_{kk}": v for kk, v in errs(cut(q.t()), ref).items()})
                    timed("cutlass", [lambda qt=qt: cut(qt) for qt in qts], lambda: cut(q.t()), fp8_bytes)
                except Exception as e:  # noqa: BLE001
                    row["cutlass_error"] = repr(e)[:300]
            try:
                got = op(x, q, s)
                torch.cuda.synchronize()
                row.update({f"w8a16_{kk}": v for kk, v in errs(got, ref).items()})
                again = op(x, q, s)  # determinism (fixed-order split-K reduction; counters reset by the kernel)
                row["w8a16_deterministic"] = bool(torch.equal(got, again))
                timed("w8a16", [lambda qq=qq: op(x, qq, s) for qq in qs], lambda: op(x, q, s), fp8_bytes)
            except Exception as e:  # noqa: BLE001
                row["w8a16_error"] = repr(e)[:300]
            sweep = {}
            for cname in sweep_names:
                kind, bm = K8.CONFIGS[cname][:2]
                if (bm == 1 and m > 1) or (kind == "gemv" and m > 8) or (bm > 16 and m < bm // 2):
                    continue  # pointless pairings (gemv rows unrolled per BLOCK_M, M-tiling for big tiles)
                try:
                    g = K8.launch(x, q, s_flat, cname)
                    e = errs(g, ref)["rel_max_err"]
                    tc = graph_us([lambda qq=qq: K8.launch(x, qq, s_flat, cname) for qq in qs], args.iters)
                    sweep[cname] = {"us": round(tc, 3), "rel_max_err": e,
                                    "split": K8.plan(m, n, k, props.multi_processor_count, cname)["split"]}
                except Exception as ex:  # noqa: BLE001
                    sweep[cname] = {"error": repr(ex)[:200]}
            if sweep:
                ok = {c: v["us"] for c, v in sweep.items() if "us" in v}
                row["sweep"] = sweep
                if ok:
                    row["sweep_best"] = min(ok, key=ok.get)
                    row["sweep_best_us"] = ok[row["sweep_best"]]
            for b in ("cutlass", "w8a16"):
                if f"{b}_us" in row and "cublas_us" in row:
                    row[f"{b}_speedup_vs_cublas"] = round(row["cublas_us"] / row[f"{b}_us"], 3)
            rows.append(row)
            print(json.dumps(row), flush=True)
        del ws_bf16, qs, qts, deq
        torch.cuda.empty_cache()

    # Per draft pass (18 linears): sum of count * us per backend and M.
    per_pass = []
    for m in MS:
        rec = {"M": m}
        for b in ("cublas", "cutlass", "w8a16", "sweep_best"):
            for suf in ("_us", "_hot_us") if b != "sweep_best" else ("_us",):
                key = b + suf
                sel = [r for r in rows if r["M"] == m]
                if sel and all(key in r for r in sel):
                    rec[key.replace("_us", "_pass_us")] = round(sum(r[key] * r["count"] for r in sel), 2)
        if "cublas_pass_us" in rec:
            for b in ("cutlass", "w8a16", "sweep_best"):
                if f"{b}_pass_us" in rec:
                    rec[f"{b}_pass_saving_us"] = round(rec["cublas_pass_us"] - rec[f"{b}_pass_us"], 2)
        per_pass.append(rec)
        print(json.dumps({"per_pass": rec}), flush=True)
    bytes_bf16 = sum(2 * n * k * c for _, n, k, c in SHAPES)
    bytes_fp8 = sum((n * k + 4 * n) * c for _, n, k, c in SHAPES)
    info.update({"pass_weight_bytes_bf16": bytes_bf16, "pass_weight_bytes_fp8": bytes_fp8, "per_pass": per_pass})
    with open(os.path.join(out_dir, "w8a16_gemv_bench.json"), "w") as f:
        json.dump({"info": info, "rows": rows}, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
