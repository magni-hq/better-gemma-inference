"""Kernel lab: why is cuBLAS's gate_up GEMM ~4% faster than the served fused CuTe kernel at prefill sizes?

Run on Modal inside the pinned vLLM image:
    g4bench modal script --path kernels/fused_mlp_clock_probe.py --execute [-- --m=4096,8704 --secs=3]
For M in --m: (1) torch.profiler trace of cuBLAS 13.10 ``torch.mm`` on the gate_up shape and of the served fused
kernel: kernel name, grid, block, registers/thread, shared memory, occupancy (kineto args); (2) sustained loops
(~--secs each, cuBLAS / served alternated twice) with ``nvidia-smi`` sampled every 100 ms: SM clock, power, throttle
reasons, and the loop's TFLOPS, so TFLOPS / (SM clock x 188 SMs x 1024 FLOP/clk) = efficiency per clock;
(3) if cuobjdump exists, the SASS instruction mix of the cuBLAS kernel. Writes $G4_OUT_DIR/fused_mlp_clock_probe.json.
"""

from __future__ import annotations

import collections
import contextlib
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("G4_OUT_DIR", ".")
K, I = 3840, 15360


def smi_start(period_ms=100):
    return subprocess.Popen(
        ["nvidia-smi", "--query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,"
         "clocks_event_reasons.active", "--format=csv,noheader,nounits", f"-lms={period_ms}"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def smi_stop(p):
    p.terminate()
    try:
        out = p.communicate(timeout=5)[0]
    except subprocess.TimeoutExpired:
        p.kill()
        out = p.communicate()[0]
    rows = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            rows.append({"sm": float(parts[1]), "mem": float(parts[2]), "w": float(parts[3]),
                         "t": float(parts[4]), "why": parts[5]})
        except ValueError:
            continue
    return rows


def main() -> int:
    if "--stock" not in sys.argv and not os.environ.get("G4_FMLP_CHILD"):
        sys.path.insert(0, HERE)
        from fused_mlp_bench import reexec_with_cublas
        return reexec_with_cublas(os.path.abspath(__file__))
    import torch

    arg = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in sys.argv[1:] if "=" in a}
    ms = [int(x) for x in arg.get("--m", "4096,8704").split(",")]
    secs = float(arg.get("--secs", "3"))
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    res = {"gpu": props.name, "sms": props.multi_processor_count, "ld_preload": os.environ.get("LD_PRELOAD", "")}
    try:
        res["smi_q"] = subprocess.run(["nvidia-smi", "-q", "-d", "CLOCK,POWER,PERFORMANCE"], capture_output=True,
                                      text=True, timeout=30).stdout[-4000:]
    except Exception as e:  # noqa: BLE001
        res["smi_q"] = repr(e)
    torch.backends.cuda.matmul.allow_tf32 = False

    sys.path.insert(0, os.path.join(HERE, "cute_gemm"))
    import cutlass
    import cutlass.cute as cute
    import cutlass.torch as cutlass_torch
    from cutlass.cute.runtime import from_dlpack
    import fused_gemm as FG
    cstream = cutlass_torch.current_stream()
    max_active = cutlass.utils.HardwareInfo().get_max_active_clusters(1)

    def ct(t, rows, cols):
        return from_dlpack(t.as_strided((rows, cols, 1), (t.stride(0), 1, rows * t.stride(0))),
                           assumed_align=16).mark_layout_dynamic(leading_dim=1)

    torch.manual_seed(0)
    w = (torch.randn(2 * I, K, device=dev, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    w_il = FG.interleave(w)
    xs = torch.randn(512, K, device=dev, dtype=torch.bfloat16)
    os_ = torch.empty(512, I, device=dev, dtype=torch.bfloat16)
    fns = {}
    for name, tile in (("t128x256x64", (128, 256, 64)), ("t128x128x64", (128, 128, 64))):
        with contextlib.redirect_stdout(io.StringIO()):
            fns[name] = cute.compile(FG.Sm120FusedMlpKernel(cutlass.Float32, tile), ct(xs, 512, K),
                                     ct(w_il, 2 * I, K), ct(os_, 512, I), max_active, cstream)
    res["per_m"] = {}
    cublas_names = set()
    for m in ms:
        x = torch.randn(m, K, device=dev, dtype=torch.bfloat16)
        y = torch.empty(m, 2 * I, device=dev, dtype=torch.bfloat16)
        o = torch.empty(m, I, device=dev, dtype=torch.bfloat16)
        ca, cb, co = ct(x, m, K), ct(w_il, 2 * I, K), ct(o, m, I)
        kf = {"cublas_gemm": lambda: torch.mm(x, w.t(), out=y),
              "served_t128x256x64": lambda: fns["t128x256x64"](ca, cb, co, cstream),
              "t128x128x64": lambda: fns["t128x128x64"](ca, cb, co, cstream)}
        for f in kf.values():
            f()
        torch.cuda.synchronize()
        # (1) launch parameters from the profiler
        from torch.profiler import ProfilerActivity, profile
        trace = os.path.join(OUT, f"trace_m{m}.json")
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for f in kf.values():
                f()
            torch.cuda.synchronize()
        prof.export_chrome_trace(trace)
        launches = []
        with open(trace) as fh:
            for ev in json.load(fh).get("traceEvents", []):
                if ev.get("cat") == "kernel":
                    a = ev.get("args", {})
                    launches.append({"name": ev.get("name", "")[:300], "dur_us": ev.get("dur"),
                                     **{k: a.get(k) for k in ("grid", "block", "registers per thread",
                                                              "shared memory", "blocks per SM", "warps per SM",
                                                              "est. achieved occupancy %")}})
        os.remove(trace)
        cublas_names.update(ln["name"] for ln in launches if "kernel_cutlass" not in ln["name"]
                            and "Sm120Fused" not in ln["name"])
        print(json.dumps({"M": m, "launches": launches}), flush=True)
        # (2) sustained loops with clock sampling
        fl = 2 * m * 2 * I * K
        loops = []
        for rep in range(2):
            for name, f in kf.items():
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(5):
                    f()
                e.record()
                torch.cuda.synchronize()
                per = s.elapsed_time(e) / 5
                n = max(10, int(secs * 1000 / per))
                p = smi_start()
                time.sleep(0.3)
                s.record()
                for _ in range(n):
                    f()
                e.record()
                torch.cuda.synchronize()
                ms_ = s.elapsed_time(e) / n
                smi = smi_stop(p)
                mid = smi[len(smi) // 4: max(len(smi) // 4 + 1, 3 * len(smi) // 4)] or smi
                clk = statistics.median(r["sm"] for r in mid) if mid else float("nan")
                tf = fl / ms_ / 1e9
                row = {"M": m, "rep": rep, "kernel": name, "ms": round(ms_, 5), "tflops": round(tf, 1),
                       "sm_mhz": clk, "watts": statistics.median(r["w"] for r in mid) if mid else None,
                       "temp": max((r["t"] for r in mid), default=None),
                       "why": collections.Counter(r["why"] for r in mid).most_common(2),
                       "eff_per_clock": round(tf * 1e12 / (clk * 1e6 * props.multi_processor_count * 1024), 4)}
                loops.append(row)
                print(json.dumps(row), flush=True)
        res["per_m"][str(m)] = {"launches": launches, "loops": loops}
        with open(os.path.join(OUT, "fused_mlp_clock_probe.json"), "w") as fh:
            json.dump(res, fh, indent=1)
        del x, y, o
        torch.cuda.empty_cache()
    # (3) SASS instruction mix of the cuBLAS kernel(s)
    cuobj = shutil.which("cuobjdump") or ("/usr/local/cuda/bin/cuobjdump"
                                          if os.path.exists("/usr/local/cuda/bin/cuobjdump") else None)
    res["cuobjdump"] = cuobj
    lt = [p for p in open("/proc/self/maps").read().split() if "libcublasLt.so" in p]
    res["sass"] = {}
    if cuobj and lt:
        for nm in sorted(cublas_names)[:3]:
            short = nm.split("(")[0].replace("void ", "").strip()
            try:
                t0 = time.time()
                r = subprocess.run([cuobj, "-sass", "-arch", "sm_120", "-fun", short, lt[0]], capture_output=True,
                                   text=True, timeout=240)
                txt = r.stdout
                ops = collections.Counter(mm.group(1) for mm in re.finditer(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)", txt))
                res["sass"][short] = {"rc": r.returncode, "s": round(time.time() - t0, 1), "chars": len(txt),
                                      "err": r.stderr[-300:], "ops": ops.most_common(40),
                                      "head": "\n".join(l for l in txt.splitlines() if "Function" in l or ".text" in l)[:600]}
            except Exception as e:  # noqa: BLE001
                res["sass"][short] = {"error": repr(e)[:300]}
            print(json.dumps({"sass": short, **{k: v for k, v in res["sass"][short].items() if k != "head"}})[:3000],
                  flush=True)
    with open(os.path.join(OUT, "fused_mlp_clock_probe.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
