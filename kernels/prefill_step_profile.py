"""Prefill-step efficiency: one 8K-prompt mixed step of a served torch trace, plus BF16 GEMM peak / prefill shapes.

    g4bench modal script --path kernels/prefill_step_profile.py --max-usd 3 --execute -- [<run_id> [<point_id>]]

Part 1 (trace): every engine step with a prefill chunk (``execute_context_N(T)`` with N > 0) is windowed by CPU
annotation time ([this step's annotation start, next step's annotation start]); with --no-async-scheduling the GPU
work of a step ends before the next step begins on the CPU. All GPU kernels / memcpys / memsets that START in the
window are taken by time (any stream, launch correlation not needed, so cuBLAS / CuTe / Triton all count). Prints wall,
GPU span, busy (union of intervals), kernel sum and gap buckets; dumps every event of each prefill step (name, start,
duration, stream, grid, block, launch time of the matching runtime call) to $G4_OUT_DIR/prefill_steps.json for
offline categorisation.

Part 2 (GEMM, fresh process with cuBLAS 13.10 preloaded like the server): dense BF16 peak from large square and
prefill-shaped matmuls, SM clock / power sampled during the peak loop, and F.linear at the target's prefill shapes
for M in --m (default 7234 = the profiled 8K step's rows, 8704 = the token budget).
"""

from __future__ import annotations

import bisect
import collections
import glob
import gzip
import json
import os
import subprocess
import sys
import time

RUN = ("20261125T222626Z-vllm-0.33.0-v2-lead-tree5-c4n25-b8704-pc2l16-tva-fmlp-sm-dkv8a-lmhq-ta6av7-llt-"
       "rtx-pro-6000-sex1-5adf8355-14cb")
OUT = os.environ.get("G4_OUT_DIR", ".")
HERE = os.path.abspath(__file__)

# (name, N, K) of the target's linears (gemm_bench.py SHAPES) plus the unfused gate_up reference
SHAPES = [("sliding.qkv", 8192, 3840), ("sliding.o", 3840, 4096), ("global.qkv", 8704, 3840),
          ("global.o", 3840, 8192), ("mlp.gate_up", 30720, 3840), ("mlp.down", 3840, 15360)]


def union(iv: list[tuple[float, float]]) -> float:
    tot, end = 0.0, -1e30
    for a, b in sorted(iv):
        if b <= end:
            continue
        tot += b - max(a, end)
        end = b
    return tot


def trace_part(run: str, pid: str | None) -> None:
    base = f"/results/runs/{run}/points"
    pid = pid or sorted(os.listdir(base))[0]
    f = glob.glob(f"{base}/{pid}/torch_trace/*.json.gz")[0]
    ev = [e for e in json.load(gzip.open(f))["traceEvents"] if e.get("ph") == "X"]
    steps = sorted((e for e in ev if e.get("cat") == "user_annotation"
                    and str(e.get("name", "")).startswith("execute_context_")), key=lambda e: e["ts"])
    gpu = sorted((e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")), key=lambda e: e["ts"])
    gts = [e["ts"] for e in gpu]
    launch = {}
    for e in ev:
        if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {}):
            launch[e["args"]["correlation"]] = (e["ts"], e["name"])
    rt = sorted((e for e in ev if e.get("cat") in ("cuda_runtime", "cuda_driver")), key=lambda e: e["ts"])
    rts = [e["ts"] for e in rt]
    print(f"trace {os.path.basename(f)}: {len(gpu)} gpu events, {len(steps)} steps", flush=True)
    dump = []
    for i, s in enumerate(steps[:-1]):
        if s["name"].startswith("execute_context_0("):
            continue
        t0, t1 = s["ts"], steps[i + 1]["ts"]
        w = gpu[bisect.bisect_left(gts, t0):bisect.bisect_left(gts, t1)]
        if not w:
            continue
        ks = [k for k in w if k.get("cat") == "kernel"]
        span = max(k["ts"] + k["dur"] for k in w) - w[0]["ts"]
        busy = union([(k["ts"], k["ts"] + k["dur"]) for k in w])
        ksum = sum(k["dur"] for k in ks)
        streams = collections.Counter(k.get("args", {}).get("stream") for k in w)
        gaps = collections.Counter()
        end = w[0]["ts"] + w[0]["dur"]
        for a, b in zip(w, w[1:]):
            end = max(end, a["ts"] + a["dur"])
            g = b["ts"] - end
            if g > 0:
                key = "<2us" if g < 2 else "2-10us" if g < 10 else "10-100us" if g < 100 else ">=100us"
                gaps[key] += g
                gaps["n" + key] += 1
        print(f"\nstep {s['name']}: wall {(t1 - t0) / 1e3:.2f} ms, CPU annotation {s['dur'] / 1e3:.2f} ms, "
              f"first GPU event +{(w[0]['ts'] - t0) / 1e3:.2f} ms, GPU span {span / 1e3:.2f} ms, busy {busy / 1e3:.2f} "
              f"ms, kernel sum {ksum / 1e3:.2f} ms, {len(ks)} kernels, {len(w) - len(ks)} memcpy/memset, "
              f"streams {dict(streams)}", flush=True)
        print("   gaps (ms / count): " + ", ".join(f"{k} {gaps[k] / 1e3:.3f} / {gaps['n' + k]}"
                                                 for k in ("<2us", "2-10us", "10-100us", ">=100us")), flush=True)
        agg, cnt = collections.Counter(), collections.Counter()
        for k in ks:
            agg[k["name"][:110]] += k["dur"]
            cnt[k["name"][:110]] += 1
        for n, d in agg.most_common(30):
            print(f"   {d / 1e3:8.3f} ms x{cnt[n]:5d}  {n}", flush=True)
        r = rt[bisect.bisect_left(rts, t0):bisect.bisect_left(rts, t1)]
        ragg = collections.Counter()
        for e in r:
            ragg[e["name"]] += e["dur"]
        print("   host runtime calls (ms): " + ", ".join(f"{n} {d / 1e3:.2f}" for n, d in ragg.most_common(8)))
        rows = []
        for k in w:
            a = k.get("args", {})
            lt = launch.get(a.get("correlation"))
            rows.append({"n": k["name"], "c": k.get("cat"), "ts": round(k["ts"] - t0, 3), "dur": k["dur"],
                         "st": a.get("stream"), "grid": a.get("grid"), "block": a.get("block"),
                         "smem": a.get("shared memory"), "regs": a.get("registers per thread"),
                         "launch": None if lt is None else round(lt[0] - t0, 3), "api": None if lt is None else lt[1]})
        dump.append({"step": s["name"], "wall_us": t1 - t0, "cpu_us": s["dur"], "events": rows})
    with open(os.path.join(OUT, "prefill_steps.json"), "w") as fh:
        json.dump(dump, fh)
    for cfg in glob.glob("/cache*/**/models--google--gemma-4-12B-it/snapshots/*/config.json", recursive=True)[:1] + \
            glob.glob(os.path.join(os.environ.get("HF_HOME", "/nonexistent"), "hub/models--*/snapshots/*/config.json")):
        try:
            c = json.load(open(cfg))
            t = c.get("text_config", c)
            print(cfg.split("/models--")[-1][:60], json.dumps({k: t.get(k) for k in (
                "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                "num_global_key_value_heads", "head_dim", "global_head_dim", "sliding_window", "layer_types",
                "attention_k_eq_v", "vocab_size", "num_kv_shared_layers")}), flush=True)
        except Exception as ex:  # noqa: BLE001
            print("config", cfg, ex)


def gemm_part(ms: list[int]) -> None:
    import ctypes

    import torch
    import torch.nn.functional as F

    lib = [x for x in open("/proc/self/maps").read().split() if "libcublasLt.so" in x]
    torch.ones(1, device="cuda") @ torch.ones(1, 1, device="cuda")
    lib = [x for x in open("/proc/self/maps").read().split() if "libcublasLt.so" in x]
    print(json.dumps({"cublasLt": ctypes.CDLL(lib[0]).cublasLtGetVersion() if lib else None, "lib": lib[:1],
                      "gpu": torch.cuda.get_device_name(), "torch": torch.__version__}), flush=True)

    def bench(fn, iters: int) -> float:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(iters):
            fn()
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b) / iters

    dev, bf = "cuda", torch.bfloat16
    peak = {}
    for n in (4096, 8192, 12288, 16384):
        x, y = torch.randn(n, n, device=dev, dtype=bf), torch.randn(n, n, device=dev, dtype=bf)
        if n == 16384:  # sample clocks while a long loop runs
            smi = subprocess.Popen(["bash", "-c", "sleep 1.5; nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,"
                                    "power.draw,power.limit,temperature.gpu --format=csv,noheader"],
                                   stdout=subprocess.PIPE, text=True)
            t = bench(lambda: x @ y, 300)
            print("clocks during 16384^3 loop:", smi.communicate()[0].strip(), flush=True)
        else:
            t = bench(lambda: x @ y, 50)
        peak[f"sq{n}"] = round(2 * n ** 3 / t / 1e9, 1)
        del x, y
    print("square matmul TFLOPS", json.dumps(peak), flush=True)
    torch.manual_seed(0)
    for m in ms:
        for name, n, k in SHAPES:
            x = torch.randn(m, k, device=dev, dtype=bf)
            w = torch.randn(n, k, device=dev, dtype=bf) * 0.02
            t = bench(lambda: F.linear(x, w), 30)
            print(json.dumps({"M": m, "shape": name, "N": n, "K": k, "ms": round(t, 4),
                              "tflops": round(2 * m * n * k / t / 1e9, 1)}), flush=True)
            del x, w
    # LM head at the rows of a mixed step (decode rows + 1 per prefill request) and at all rows
    w = torch.randn(262144, 3840, device=dev, dtype=bf) * 0.02
    for m in (127, 177):
        x = torch.randn(m, 3840, device=dev, dtype=bf)
        t = bench(lambda: F.linear(x, w), 30)
        print(json.dumps({"M": m, "shape": "lm_head", "ms": round(t, 4), "gbs": round(2 * 262144 * 3840 / t / 1e6, 1)}))
    # elementwise bandwidth reference: a 7234 x 3840 BF16 copy (read + write)
    x = torch.randn(8704, 3840, device=dev, dtype=bf)
    y = torch.empty_like(x)
    t = bench(lambda: y.copy_(x), 50)
    print(json.dumps({"copy_8704x3840_us": round(t * 1e3, 2), "gbs": round(2 * x.numel() * 2 / t / 1e6, 1)}))


def main() -> int:
    if "--gemm" in sys.argv:
        ms = next((a[4:] for a in sys.argv if a.startswith("--m=")), "7234,8704")
        gemm_part([int(v) for v in ms.split(",")])
        return 0
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    trace_part(args[0] if args else RUN, args[1] if len(args) > 1 else None)
    found = sorted(glob.glob("/opt/cublas-13.10/nvidia/cu*/lib/libcublas*.so.13"))
    if not found:
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--quiet", "--target", "/tmp/cb",
                        "nvidia-cublas==13.10.0.20"], check=False)
        found = sorted(glob.glob("/tmp/cb/nvidia/cu*/lib/libcublas*.so.13"))
    lt = [x for x in found if "libcublasLt.so" in x]
    blas = [x for x in found if "libcublas.so" in x]
    env = dict(os.environ)
    if lt and blas:
        env["LD_PRELOAD"] = f"{lt[0]}:{blas[0]}"
        env["LD_LIBRARY_PATH"] = f"{os.path.dirname(lt[0])}:{os.environ.get('LD_LIBRARY_PATH', '')}"
    else:
        print("cuBLAS 13.10 not found; GEMM part on the image's cuBLAS", found)
    sys.stdout.flush()
    p = subprocess.run([sys.executable, HERE, "--gemm", *[a for a in sys.argv[1:] if a.startswith("--m=")]], env=env,
                       capture_output=True, text=True)
    print(p.stdout, flush=True)
    if p.returncode:
        print(p.stderr[-3000:])
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
