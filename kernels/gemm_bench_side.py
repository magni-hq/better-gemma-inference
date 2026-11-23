"""Kernel lab: kernels/gemm_bench.py under the cuBLAS build the lead serves with (13.10, preloaded like the server).

Serving configs request ``G4_CUBLAS: "13.10"`` (LD_PRELOAD of the side install); a plain ``modal script`` run of
gemm_bench.py uses the image's stock cuBLAS. This wrapper preloads the side install (``/opt/cublas-13.10`` on the
experimental image, else a pip install into /tmp) and runs gemm_bench.py in fresh processes, once per variant:
default cuBLAS heuristics and ``--tunable`` (PyTorch TunableOp search). Extra args go to gemm_bench.py.

    g4bench modal script --path kernels/gemm_bench_side.py --max-usd 2 --execute -- --m=176,256,320
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("G4_OUT_DIR", ".")


def libs() -> list[str]:
    found = sorted(glob.glob("/opt/cublas-13.10/nvidia/cu*/lib/libcublas*.so.13"))
    if not found:
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--quiet", "--target", "/tmp/cb",
                        "nvidia-cublas==13.10.0.20"], check=False)
        found = sorted(glob.glob("/tmp/cb/nvidia/cu*/lib/libcublas*.so.13"))
    return found


def main() -> int:
    ls = libs()
    lt = [x for x in ls if "libcublasLt.so" in x]
    blas = [x for x in ls if "libcublas.so" in x]
    if not (lt and blas):
        print(json.dumps({"error": "cuBLAS 13.10 not found", "libs": ls}))
        return 1
    env = {**os.environ, "LD_PRELOAD": f"{lt[0]}:{blas[0]}",
           "LD_LIBRARY_PATH": f"{os.path.dirname(lt[0])}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
    for label, extra in (("default", []), ("tunable", ["--tunable"])):
        out = os.path.join(OUT, label)
        os.makedirs(out, exist_ok=True)
        p = subprocess.run([sys.executable, os.path.join(HERE, "gemm_bench.py"), *sys.argv[1:], *extra],
                           env={**env, "G4_OUT_DIR": out}, capture_output=True, text=True)
        loaded = [l for l in open("/proc/self/maps").read().split() if "libcublasLt" in l][:1]
        print(json.dumps({"variant": label, "rc": p.returncode, "preload": lt[0], "self_maps": loaded}), flush=True)
        print(p.stdout[-6000:], flush=True)
        if p.returncode:
            print(p.stderr[-1500:], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
