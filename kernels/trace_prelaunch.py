"""Summarize host time before the first kernel launch in mixed (prefill + decode) engine steps of a torch trace.

Run remotely next to the trace (traces with Python stacks are too large to pull locally):
    g4bench modal script --path kernels/trace_prelaunch.py --execute -- <run_id> [<point_id>]
Reads /results/runs/<run_id>/points/<point_id or the only point>/torch_trace/*.json.gz and prints, per mixed step
(``execute_context_<n>`` with n > 0 prefill tokens), the time from the step's start to its first CUDA launch, and
the Python functions that occupy that window (exclusive-ish: functions longer than 0.2 ms, averaged per step).
"""

import collections
import glob
import gzip
import json
import os
import sys


def main() -> None:
    run = sys.argv[1]
    base = f"/results/runs/{run}/points"
    pid = sys.argv[2] if len(sys.argv) > 2 else sorted(os.listdir(base))[0]
    f = glob.glob(f"{base}/{pid}/torch_trace/*.json.gz")[0]
    ev = [e for e in json.load(gzip.open(f))["traceEvents"] if e.get("ph") == "X"]
    steps = sorted((e for e in ev if e.get("cat") == "user_annotation"
                    and str(e.get("name", "")).startswith("execute_context_")
                    and not str(e["name"]).startswith("execute_context_0(")), key=lambda e: e["ts"])
    launches = sorted((e for e in ev if e.get("cat") == "cuda_runtime" and "aunch" in e["name"]), key=lambda e: e["ts"])
    py = [e for e in ev if e.get("cat") == "python_function" and e["dur"] > 200]
    lts = [e["ts"] for e in launches]
    import bisect

    syncs = [e for e in ev if e.get("cat") == "cuda_runtime" and any(
        k in e["name"] for k in ("Synchronize", "Memcpy", "EventQuery")) and e["dur"] > 100]
    agg, sagg, pre, gaps, n = collections.Counter(), collections.Counter(), [], [], 0
    for s in steps[:20]:
        i = bisect.bisect_left(lts, s["ts"])
        j = bisect.bisect_right(lts, s["ts"] + s["dur"])
        L = launches[i:j]
        if len(L) < 2:
            continue
        n += 1
        pre.append((L[0]["ts"] - s["ts"]) / 1000)
        # longest CPU interval between consecutive launches inside the step
        g = max(range(len(L) - 1), key=lambda q: L[q + 1]["ts"] - (L[q]["ts"] + L[q]["dur"]))
        g0, g1 = L[g]["ts"] + L[g]["dur"], L[g + 1]["ts"]
        gaps.append(round((g1 - g0) / 1000, 2))
        for e in py:  # python frames that start inside the gap (deepest work done there)
            if g0 <= e["ts"] and e["ts"] + e["dur"] <= g1 + 50:
                agg[e["name"][:110]] += e["dur"]
        for e in syncs:
            if g0 - 50 <= e["ts"] <= g1:
                sagg[e["name"][:60]] += e["dur"]
    kern = sorted((e for e in ev if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    kend = [e["ts"] + e["dur"] for e in kern]
    kst = [e["ts"] for e in kern]
    bagg, bgap, bm = collections.Counter(), [], 0
    for s in steps[:20]:
        q = bisect.bisect_left(kst, s["ts"]) - 1  # last kernel that started before the step's CPU start
        if q < 0:
            continue
        w0 = max(kend[: q + 1][-50:])  # GPU end of the previous step (approx.)
        nk = kst[bisect.bisect_left(kst, s["ts"])] if bisect.bisect_left(kst, s["ts"]) < len(kst) else s["ts"]
        if nk - w0 <= 0:
            continue
        bm += 1
        bgap.append(round((nk - w0) / 1000, 2))
        for e in py:
            if w0 <= e["ts"] and e["ts"] + e["dur"] <= nk:
                bagg[e["name"][:110]] += e["dur"]
    print(f"GPU idle before mixed steps (prev kernel end -> first kernel) ms: {bgap}")
    for name, v in bagg.most_common(40):
        print(f"   {v / 1000 / max(bm, 1):7.2f} ms  {name}")
    print(f"mixed steps analysed: {n}; pre-launch ms: {[round(x, 2) for x in pre]}")
    print(f"longest in-step launch gap ms: {gaps}")
    print("sync calls in those gaps (ms per step):", {k: round(v / 1000 / max(n, 1), 2) for k, v in sagg.items()})
    for name, v in agg.most_common(45):
        print(f"{v / 1000 / max(n, 1):7.2f} ms  {name}")


if __name__ == "__main__":
    main()
