"""Kernel lab: decode-sized (small M) gate_up + GELU*mul paths under CUDA graphs (fused_mlp patch, D-136).

Run on Modal:  g4bench modal script --path kernels/fused_mlp_small_bench.py --execute
Per M, one CUDA graph of 8 back-to-back calls is captured per path and replayed (no host overhead):
  upstream   F.linear(x, W) + torch.compile'd gelu_mul (Inductor) on the ORIGINAL weight
  op         the fused_mlp op (small path: F.linear on the interleaved weight + the patch's Triton pair kernel)
  gemm_il    F.linear on the interleaved weight alone; gelu_ind / gelu_pairs: the activation kernels alone
  cute_*     the fused CuTe kernel forced at this M (tiles 128x128x64 / 128x256x64 / 64x128x64)
cuBLAS 13.10 preloaded as in kernels/fused_mlp_bench.py. Writes $G4_OUT_DIR/small_bench.json.
"""

from __future__ import annotations

import importlib.util
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fused_mlp_bench as B  # noqa: E402


def main() -> int:
    if "--stock" not in sys.argv and not os.environ.get("G4_FMLP_CHILD"):
        return B.reexec_with_cublas(os.path.abspath(__file__))
    import torch
    import torch.nn.functional as F

    os.environ.setdefault("G4_FUSED_MLP", "1")
    path = os.path.join(os.path.dirname(HERE), "src", "g4bench", "patches", "fused_mlp.py")
    spec = importlib.util.spec_from_file_location("g4patch_runtime_fused_mlp", path)
    P = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = P
    spec.loader.exec_module(P)
    P.TILES["t64x128x64"] = (64, 128, 64)
    dev = torch.device("cuda")
    K, I = 3840, 15360
    torch.manual_seed(0)
    w0 = (torch.randn(2 * I, K, device=dev) * 0.02).to(torch.bfloat16)

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(w0.clone(), requires_grad=False)

    lyr = Layer()
    P.get_op()
    P._after_load(lyr)
    w = lyr.weight
    op = torch.ops.g4fmlp.gate_up_act
    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.cache_size_limit = 64
    gelu_mul = torch.compile(lambda y: F.gelu(y[:, :I], approximate="tanh") * y[:, I:], dynamic=False)
    REP = 8

    def graph_ms(fn):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(REP):
                fn()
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
            ts.append(a.elapsed_time(b) / (10 * REP) * 1000)
        return round(statistics.median(ts), 2)   # us per call

    rows = []
    for m in (4, 16, 64, 100, 160, 256, 320, 512, 768):
        x = torch.randn(m, K, device=dev, dtype=torch.bfloat16)
        y = F.linear(x, w)
        out = torch.empty(m, I, device=dev, dtype=torch.bfloat16)
        r = {"M": m,
             "upstream": graph_ms(lambda: gelu_mul(F.linear(x, w0))),
             "op": graph_ms(lambda: op(x, w)),
             "gemm_il": graph_ms(lambda: F.linear(x, w)),
             "gemm_orig": graph_ms(lambda: F.linear(x, w0)),
             "gelu_ind": graph_ms(lambda: gelu_mul(y)),
             "gelu_pairs": graph_ms(lambda: P.gelu_pairs(y, out))}
        for t in P.TILES:
            try:
                r["cute_" + t] = graph_ms(lambda t=t: P._CUTE.run(x, w, out, t))
            except Exception as e:  # noqa: BLE001
                r["cute_" + t] = repr(e)[:120]
        rows.append(r)
        print(json.dumps(r), flush=True)
    with open(os.path.join(os.environ.get("G4_OUT_DIR", "."), "small_bench.json"), "w") as f:
        json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
