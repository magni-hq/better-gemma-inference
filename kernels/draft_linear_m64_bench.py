"""Kernel lab: one draft pass of linears at 33-64 rows (c > 32): cuBLAS BF16 (served) vs W8A16 configs vs FP8xFP8.

Run on Modal inside the pinned vLLM image:
    g4bench modal script --path kernels/draft_linear_m64_bench.py --execute [-- --ms 48,64]
Shapes: the 16 per-pass linears of the Gemma 4 12B MTP draft (3 sliding layers: q 1024->4096, o 4096->1024, gate_up
1024->16384, down 8192->1024; 1 full layer: q 1024->8192, o 8192->1024, same MLP). Each variant is one CUDA graph of
the 16 launches in pass order (weights 141.6 M params: 283 MB BF16 / 142 MB FP8, > L2, so every pass reads cold):
  bf16           torch.matmul with BF16 weights (cuBLAS; what serves above 32 rows)
  w8a16:<cfg>    kernels/w8a16_gemv.py with FP8 weights, BF16 activations (cfg: built-in or swept BLOCK_N/K/warps/stages)
  fp8x8          per-row FP8 activation quant (torch ops) + torch._scaled_mm, per-channel weight scales
  fp8x8_mm_only  the _scaled_mm launches alone (pre-quantized activations): the bound for a fused quant prologue
Prints us per pass, the bytes floor (FP8 weights at 1.46 TB/s), and max relative error vs bf16 per variant.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w8a16_gemv as W  # noqa: E402

SHAPES = [(4096, 1024), (1024, 4096), (16384, 1024), (1024, 8192)] * 3 + [(8192, 1024), (1024, 8192), (16384, 1024),
                                                                          (1024, 8192)]
SWEEP = {"m64_n32_k128_w4_s4": ("dot", 64, 32, 128, 4, 4), "m64_n64_k64_w4_s4": ("dot", 64, 64, 64, 4, 4),
         "m64_n128_k128_w8_s3": ("dot", 64, 128, 128, 8, 3), "m64_n64_k128_w8_s4": ("dot", 64, 64, 128, 8, 4),
         "m64_n32_k256_w4_s3": ("dot", 64, 32, 256, 4, 3)}


def graph_us(fn, reps=50):
    fn()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    best = 1e30
    for _ in range(3):
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(reps):
            g.replay()
        en.record()
        torch.cuda.synchronize()
        best = min(best, st.elapsed_time(en) * 1000 / reps)
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="40,64")
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(0)
    W.CONFIGS.update(SWEEP)
    ws_bf = [torch.randn(n, k, device=dev).to(torch.bfloat16) * 0.02 for n, k in SHAPES]
    q8, s8 = [], []
    for w in ws_bf:
        s = (w.float().abs().amax(1) / 448.0).clamp(min=1e-12)
        q8.append((w.float() / s[:, None]).to(torch.float8_e4m3fn).contiguous())
        s8.append(s.contiguous())
    W.ensure_workspace(dev, [(n, k) for n, k in SHAPES], configs=[None, *SWEEP])
    floor_us = sum(n * k for n, k in SHAPES) / 1.46e12 * 1e6
    for M in map(int, a.ms.split(",")):
        xs = {k: torch.randn(M, k, device=dev).to(torch.bfloat16) for k in {k for _, k in SHAPES}}
        ys = [torch.empty(M, n, device=dev, dtype=torch.bfloat16) for n, _ in SHAPES]
        ref = [xs[k] @ w.t() for (n, k), w in zip(SHAPES, ws_bf)]
        out = {"M": M, "floor_fp8_us": round(floor_us, 1)}

        def run_bf16():
            for (n, k), w, y in zip(SHAPES, ws_bf, ys):
                torch.matmul(xs[k], w.t(), out=y)
        out["bf16"] = round(graph_us(run_bf16), 1)
        for cfg in [None, *SWEEP]:
            def run_w(cfg=cfg):
                for (n, k), q, s, y in zip(SHAPES, q8, s8, ys):
                    W.launch(xs[k], q, s, cfg, out=y)
            try:
                t = graph_us(run_w)
                err = max(float(((y.float() - r.float()).norm() / r.float().norm())) for y, r in zip(ys, ref))
                out[f"w8a16:{cfg or W.config_for(M)}"] = [round(t, 1), round(err, 4)]
            except Exception as e:  # noqa: BLE001
                out[f"w8a16:{cfg}"] = repr(e)[:120]
        sb = [s.view(1, -1) for s in s8]

        def run_f8():
            for (n, k), q, s, y in zip(SHAPES, q8, sb, ys):
                x = xs[k]
                sa = (x.abs().amax(1, keepdim=True).float() / 448.0).clamp(min=1e-12)
                xq = (x.float() / sa).to(torch.float8_e4m3fn)
                y.copy_(torch._scaled_mm(xq, q.t(), scale_a=sa, scale_b=s, out_dtype=torch.bfloat16))
        try:
            t = graph_us(run_f8)
            err = max(float(((y.float() - r.float()).norm() / r.float().norm())) for y, r in zip(ys, ref))
            out["fp8x8"] = [round(t, 1), round(err, 4)]
        except Exception as e:  # noqa: BLE001
            out["fp8x8"] = repr(e)[:160]
        xq8 = {k: (xs[k].float() / 0.05).to(torch.float8_e4m3fn) for k in xs}
        sa1 = torch.full((M, 1), 0.05, device=dev)

        def run_mm_only():
            for (n, k), q, s, y in zip(SHAPES, q8, sb, ys):
                torch._scaled_mm(xq8[k], q.t(), scale_a=sa1, scale_b=s, out_dtype=torch.bfloat16, out=y)
        try:
            out["fp8x8_mm_only"] = round(graph_us(run_mm_only), 1)
        except Exception as e:  # noqa: BLE001
            out["fp8x8_mm_only"] = repr(e)[:160]
        print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
