"""Kernel lab: the ``fused_mlp`` image patch runtime outside vLLM (load hook, op, torch.compile, CUDA graphs, timing).

Run on Modal:  g4bench modal script --path kernels/fused_mlp_patch_check.py --execute
Loads src/g4bench/patches/fused_mlp.py as the runtime (as the patched gemma4.py does), runs its load hook on a random
[30720, 3840] BF16 gate_up weight (interleave in place + kernel compile + load check), then:
  * op vs reference (cuBLAS on the ORIGINAL weight + torch.compile'd gelu_mul) at several M: max abs diff, time;
  * torch.compile(dynamic=True) of a function calling the op (fake impl, no recompiles across M);
  * CUDA-graph capture + replay of the op at M = 256 (small path) and M = 1024 (fused path).
cuBLAS 13.10 is side-installed and preloaded as in kernels/fused_mlp_bench.py. Writes $G4_OUT_DIR/patch_check.json.
"""

from __future__ import annotations

import importlib.util
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fused_mlp_bench as B  # noqa: E402  (re-exec with cuBLAS 13.10)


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
    res: dict = {"min_m": P.min_m()}
    dev = torch.device("cuda")
    K, I = 3840, 15360
    torch.manual_seed(0)
    w0 = (torch.randn(2 * I, K, device=dev) * 0.02).to(torch.bfloat16)

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(w0.clone(), requires_grad=False)
            self._g4_fmlp_target = True

    lyr = Layer()
    P.get_op()
    P._after_load(lyr)
    w = lyr.weight
    res["load_check_ok"] = P._CHECKED
    op = torch.ops.g4fmlp.gate_up_act
    gelu_mul = torch.compile(lambda y: F.gelu(y[:, :I], approximate="tanh") * y[:, I:], dynamic=False)

    def bench(fn, iters=30):
        fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(3):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                fn()
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e) / iters)
        return statistics.median(ts)

    rows = []
    for m in (64, 300, 512, 858, 1024, 2048, 4096, 8192):
        x = torch.randn(m, K, device=dev, dtype=torch.bfloat16)
        ref = gelu_mul(F.linear(x, w0))
        got = op(x, w)
        it = 30 if m <= 2048 else 10
        r = {"M": m, "max_abs_vs_ref": float((got.float() - ref.float()).abs().max()),
             "ref_ms": round(bench(lambda: gelu_mul(F.linear(x, w0)), it), 4), "op_ms": round(bench(lambda: op(x, w), it), 4)}
        r["speedup"] = round(r["ref_ms"] / r["op_ms"], 4)
        rows.append(r)
        print(json.dumps(r), flush=True)
    res["rows"] = rows

    try:  # torch.compile with a dynamic batch dim: one trace serves every M
        torch._dynamo.config.cache_size_limit = 4
        cf = torch.compile(lambda x: op(x, w) * 1.0, dynamic=True, fullgraph=True)
        errs = []
        for m in (17, 300, 1000, 5000):
            x = torch.randn(m, K, device=dev, dtype=torch.bfloat16)
            errs.append(float((cf(x).float() - op(x, w).float()).abs().max()))
        res["compile_ok"], res["compile_errs"] = True, errs
    except Exception as e:  # noqa: BLE001
        res["compile_ok"], res["compile_error"] = False, repr(e)[-800:]

    for m in (256, 1024):  # CUDA graph capture + replay
        try:
            x = torch.randn(m, K, device=dev, dtype=torch.bfloat16)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                op(x, w)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y = op(x, w)
            x.copy_(torch.randn_like(x))
            g.replay()
            torch.cuda.synchronize()
            res[f"graph_{m}_max_abs"] = float((y.float() - op(x, w).float()).abs().max())
        except Exception as e:  # noqa: BLE001
            res[f"graph_{m}_error"] = repr(e)[-800:]
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}), flush=True)
    with open(os.path.join(os.environ.get("G4_OUT_DIR", "."), "patch_check.json"), "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
