"""Draft-model share of decode-only engine steps in a torch trace with Python stacks: kernels, passes, gaps.

Run remotely next to the trace (traces with Python stacks are too large to pull locally):
    g4bench modal script --path kernels/trace_draft.py --execute -- <run_id> [<point_id>] [<regex>]
A kernel is a draft kernel when its launch (runtime event with the same correlation id, including cudaGraphLaunch)
lies inside a Python frame whose name matches <regex> (default: the MRv2 speculator entry points). Per decode-only
step (``execute_context_0(...)``) it prints the draft kernel sum and GPU span (first draft kernel start -> last end:
span - sum = GPU idle inside the draft), the draft kernels by mean time per step with calls per step, the Python
frame names seen around draft launches (to check the regex), and sync-like runtime calls inside the draft frames.
"""

import bisect
import collections
import glob
import gzip
import json
import os
import re
import sys

DEFAULT = r"spec_decode/.*speculator\.py\(\d+\): (propose|_prefill|_generate_draft|sample_draft)"


def main() -> None:
    run = sys.argv[1]
    base = f"/results/runs/{run}/points"
    pid = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else sorted(os.listdir(base))[0]
    rx = re.compile(sys.argv[3] if len(sys.argv) > 3 else DEFAULT)
    f = glob.glob(f"{base}/{pid}/torch_trace/*.json.gz")[0]
    ev = [e for e in json.load(gzip.open(f))["traceEvents"] if e.get("ph") == "X"]
    steps = sorted((e for e in ev if e.get("cat") == "user_annotation"
                    and str(e.get("name", "")).startswith("execute_context_")), key=lambda e: e["ts"])
    starts = [s["ts"] for s in steps]
    py = sorted((e for e in ev if e.get("cat") == "python_function"), key=lambda e: e["ts"])
    names = collections.Counter(e["name"] for e in py if re.search(r"spec_decode|gemma4_mtp|draft", e["name"]))
    print("frames matching spec_decode|gemma4_mtp|draft (top 25 by count):")
    for n, c in names.most_common(25):
        print(f"  {c:7d}  {n[:130]}")
    dfr = [e for e in py if rx.search(e["name"])]
    # merge matched frames into disjoint intervals
    iv = []
    for e in sorted(dfr, key=lambda e: e["ts"]):
        a, b = e["ts"], e["ts"] + e["dur"]
        if iv and a <= iv[-1][1]:
            iv[-1][1] = max(iv[-1][1], b)
        else:
            iv.append([a, b])
    ivs = [x[0] for x in iv]

    def in_draft(t):
        i = bisect.bisect_right(ivs, t) - 1
        return i >= 0 and t <= iv[i][1]

    rt = {}
    syncs = collections.Counter()
    for e in ev:
        if e.get("cat") == "cuda_runtime":
            if "correlation" in e.get("args", {}):
                rt[e["args"]["correlation"]] = e
            if re.search(r"Synchronize|Memcpy(?!Async)|cudaStreamWait|EventSync|MemcpyAsync", e["name"]) and in_draft(e["ts"]):
                syncs[e["name"]] += 1
    per = collections.defaultdict(list)
    for k in ev:
        if k.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        r = rt.get(k.get("args", {}).get("correlation"))
        if r is None:
            continue
        i = bisect.bisect_right(starts, r["ts"]) - 1
        if 0 <= i < len(steps) - 1 and steps[i]["name"].startswith("execute_context_0("):
            per[i].append((in_draft(r["ts"]), r["name"], k))
    n = len(per)
    print(f"decode steps: {n}; draft frame intervals: {len(iv)}")
    if not n:
        return
    agg, cnt = collections.Counter(), collections.Counter()
    dsum = dspan = tsum = tspan = 0.0
    gaps = []
    for i, ks in per.items():
        d = sorted((k for isd, _, k in ks if isd), key=lambda k: k["ts"])
        allk = [k for _, _, k in ks]
        tsum += sum(k["dur"] for k in allk) / 1000
        tspan += (max(k["ts"] + k["dur"] for k in allk) - min(k["ts"] for k in allk)) / 1000
        if not d:
            continue
        dsum += sum(k["dur"] for k in d) / 1000
        dspan += (max(k["ts"] + k["dur"] for k in d) - d[0]["ts"]) / 1000
        end = d[0]["ts"] + d[0]["dur"]
        for a, b in zip(d, d[1:]):
            end = max(end, a["ts"] + a["dur"])
            if b["ts"] - end > 20:
                gaps.append(((b["ts"] - end) / 1000, a["name"][:40], b["name"][:40]))
        for isd, rname, k in ks:
            if isd:
                key = ("G " if "Graph" in rname else "  ") + k["name"][:110]
                agg[key] += k["dur"]
                cnt[key] += 1
    print(f"per decode step: all kernels sum {tsum / n:.2f} span {tspan / n:.2f} ms; "
          f"draft sum {dsum / n:.2f} span {dspan / n:.2f} ms")
    print(f"draft-internal GPU gaps > 20 us: {len(gaps) / n:.1f} per step, {sum(g[0] for g in gaps) / n:.3f} ms/step")
    for g in sorted(gaps, reverse=True)[:8]:
        print(f"   {g[0]:.3f} ms after {g[1]} before {g[2]}")
    print("sync-like runtime calls inside draft frames (total):", dict(syncs.most_common(8)))
    print("draft kernels (G = launched by a CUDA graph), mean ms per step, calls per step:")
    for name, v in agg.most_common(45):
        print(f"{v / 1000 / n:8.3f} ms  x{cnt[name] / n:6.1f}  {v / max(cnt[name], 1):7.1f} us/call  {name}")


if __name__ == "__main__":
    main()
