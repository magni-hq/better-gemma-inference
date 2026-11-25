"""Idle time between consecutive GPU kernels of decode-only steps, and one target layer's kernel sequence.

    g4bench modal script --path kernels/trace_gaps.py --execute -- <run_id> [<point_id>]
Kernels are taken by time (not by launch correlation), so cublas / CuTe / Triton launches are all counted.
"""

import bisect
import collections
import glob
import gzip
import json
import os
import sys


def short(n: str) -> str:
    return n.replace("triton_per_fused_", "t_").replace("triton_red_fused_", "t_")[:52]


def main() -> None:
    run = sys.argv[1]
    base = f"/results/runs/{run}/points"
    pid = sys.argv[2] if len(sys.argv) > 2 else sorted(os.listdir(base))[0]
    f = glob.glob(f"{base}/{pid}/torch_trace/*.json.gz")[0]
    ev = [e for e in json.load(gzip.open(f))["traceEvents"] if e.get("ph") == "X"]
    ks = sorted((e for e in ev if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    ts = [k["ts"] for k in ks]
    steps = sorted((e for e in ev if e.get("cat") == "user_annotation"
                    and str(e.get("name", "")).startswith("execute_context_")), key=lambda e: e["ts"])
    # decode-only GPU windows: from the first tva kernel of a step to the first one of the next step
    tva = [k["ts"] for k in ks if k["name"].startswith("_g4_tva_fwd")]
    firsts = [tva[i] for i in range(0, len(tva), 48)]
    print("kernels", len(ks), "tva", len(tva), "steps", len(steps), "windows", len(firsts))
    gap, n, sizes, walls, busy = collections.Counter(), collections.Counter(), [], [], []
    used = 0
    for a, b in zip(firsts[2:], firsts[3:]):
        w = ks[bisect.bisect_left(ts, a):bisect.bisect_left(ts, b)]
        if not 25e3 < b - a < 45e3 or len(w) < 200:
            continue
        used += 1
        sizes.append(len(w))
        walls.append(b - a)
        busy.append(sum(k["dur"] for k in w))
        for x, y in zip(w, w[1:]):
            g = y["ts"] - (x["ts"] + x["dur"])
            if g > 0:
                gap[short(x["name"]) + " -> " + short(y["name"])] += g
                n[short(x["name"]) + " -> " + short(y["name"])] += 1
    print(f"used {used}: kernels/step {sum(sizes) / used:.0f}, wall {sum(walls) / used / 1e3:.2f} ms, "
          f"busy {sum(busy) / used / 1e3:.2f} ms, idle {(sum(walls) - sum(busy)) / used / 1e3:.2f} ms")
    for k, v in gap.most_common(28):
        print(f"{v / used / 1e3:7.3f} ms x{n[k] / used:6.1f}  avg {v / n[k]:5.2f} us  {k}")
    a = firsts[4]
    i = bisect.bisect_left(ts, a)
    j = bisect.bisect_left(ts, tva[4 * 48 + 2])
    for k, p in zip(ks[i:j + 1], ks[i - 1:j]):
        print(f"  gap {k['ts'] - p['ts'] - p['dur']:6.2f}  dur {k['dur']:7.2f}  {k['name'][:80]}")


if __name__ == "__main__":
    main()
