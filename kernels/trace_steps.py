"""Per-step GPU kernel breakdown of a torch trace: which kernels fill a decode-only (or mixed) engine step.

Run remotely next to the trace (traces with Python stacks are too large to pull locally):
    g4bench modal script --path kernels/trace_steps.py --execute -- <run_id> [<point_id>] [decode|mixed]
Each engine step is the CPU interval from one ``execute_context_*`` annotation to the next. A kernel belongs to the
step whose interval contains its launch (runtime event with the same correlation id). Per step class the script
prints the mean GPU span (first kernel start -> last kernel end), summed kernel time and the top kernels by mean time
per step (with call counts per step), so the step's GPU time can be checked against roofline floors.
"""

import bisect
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
    want = sys.argv[3] if len(sys.argv) > 3 else "decode"
    f = glob.glob(f"{base}/{pid}/torch_trace/*.json.gz")[0]
    ev = [e for e in json.load(gzip.open(f))["traceEvents"] if e.get("ph") == "X"]
    steps = sorted((e for e in ev if e.get("cat") == "user_annotation"
                    and str(e.get("name", "")).startswith("execute_context_")), key=lambda e: e["ts"])
    starts = [s["ts"] for s in steps]
    rt = sorted((e for e in ev if e.get("cat") == "cuda_runtime" and "aunch" not in e["name"]), key=lambda e: e["ts"])
    gpu_other = [e for e in ev if str(e.get("cat", "")).startswith("gpu_")]
    py = [e for e in ev if e.get("cat") in ("python_function", "cuda_runtime", "user_annotation") and e["dur"] > 30]
    launch_ts = {}
    for e in ev:
        if e.get("cat") == "cuda_runtime" and "correlation" in e.get("args", {}):
            launch_ts[e["args"]["correlation"]] = e["ts"]
    per = collections.defaultdict(list)
    for k in ev:
        if k.get("cat") != "kernel":
            continue
        t = launch_ts.get(k.get("args", {}).get("correlation"))
        if t is None:
            continue
        i = bisect.bisect_right(starts, t) - 1
        if 0 <= i < len(steps) - 1:
            per[i].append(k)
    agg, cnt, spans, sums, n = collections.Counter(), collections.Counter(), [], [], 0
    for i, ks in sorted(per.items()):
        name = steps[i]["name"]
        mixed = not name.startswith("execute_context_0(")
        if (want == "mixed") != mixed:
            continue
        n += 1
        spans.append((max(k["ts"] + k["dur"] for k in ks) - min(k["ts"] for k in ks)) / 1000)
        sums.append(sum(k["dur"] for k in ks) / 1000)
        for k in ks:
            agg[k["name"][:100]] += k["dur"]
            cnt[k["name"][:100]] += 1
    print(f"{want} steps: {n}; names e.g. {[steps[i]['name'][:60] for i in list(per)[:3]]}")
    if not n:
        return
    # GPU idle gaps (> 0.15 ms) inside each step's span, with the kernels around them and the CPU step offset.
    shown = 0
    for i, ks in sorted(per.items()):
        if (want == "mixed") != (not steps[i]["name"].startswith("execute_context_0(")) or shown >= 3:
            continue
        shown += 1
        ks = sorted(ks, key=lambda k: k["ts"])
        t0 = ks[0]["ts"]
        end, tot = ks[0]["ts"] + ks[0]["dur"], 0.0
        print(f"step {steps[i]['name'][:50]}: CPU start -> first kernel {(t0 - steps[i]['ts']) / 1000:.2f} ms")
        for a, b in zip(ks, ks[1:]):
            end = max(end, a["ts"] + a["dur"])
            g = (b["ts"] - end) / 1000
            if g > 0.15:
                tot += g
                print(f"   gap {g:6.2f} ms at +{(end - t0) / 1000:6.2f}  after {a['name'][:45]}  before {b['name'][:45]}")
                if g > 0.5 and shown >= 2:  # CPU frames overlapping the gap (python stacks), longest first
                    ov = [(min(e["ts"] + e["dur"], b["ts"]) - max(e["ts"], end), e["dur"], e["name"]) for e in py
                          if e["ts"] < b["ts"] and e["ts"] + e["dur"] > end and e["dur"] < 6000]
                    lb = launch_ts.get(b.get("args", {}).get("correlation"))
                    print(f"        next kernel launched at {(lb - end) / 1000 if lb else float('nan'):+.2f} ms vs gap "
                          f"start; runtime calls in gap: "
                          f"{[(r['name'][:28], round((r['ts'] - end) / 1000, 2)) for r in rt if end - 300 <= r['ts'] < b['ts']][:12]}")
                    print("        GPU non-kernel events in gap:", [(m["cat"], m["name"][:30], round(m["dur"] / 1000, 2),
                          round((m["ts"] - end) / 1000, 2), m.get("args", {}).get("stream")) for m in gpu_other
                          if m["ts"] < b["ts"] and m["ts"] + m["dur"] > end][:8],
                          "streams a/b:", a.get("args", {}).get("stream"), b.get("args", {}).get("stream"))
                    for o, du, nm in sorted(ov, reverse=True)[:30]:
                        print(f"        {o / 1000:6.2f} of {du / 1000:7.2f} ms  {nm[:120]}")
        print(f"   gaps > 0.15 ms total {tot:.2f} ms")
    print(f"GPU span ms per step: mean {sum(spans) / n:.2f}  {[round(x, 1) for x in spans[:12]]}")
    print(f"kernel sum ms per step: mean {sum(sums) / n:.2f}")
    for name, v in agg.most_common(40):
        print(f"{v / 1000 / n:8.3f} ms  x{cnt[name] / n:6.1f}  {name}")


if __name__ == "__main__":
    main()
