"""Run from the repository root. Recompute paired results and vendor estimates."""
import json
from pathlib import Path
from statistics import geometric_mean, mean

def target(date, engine):
    data = json.loads(Path(f"configs/targets/backboard-2026-{date}.json").read_text())
    return {(p["isl"], p["conc"]): p["output_throughput"][engine] for p in data["points"]}

base = target("11-09", "vllm")
vendor = target("12-18", "backboard")
rows = {k: [] for k in base}
for path in Path("results/pairs").glob("*/paired.json"):
    job = json.loads(path.read_text())
    if job.get("matrix") != "backboard-repro-shared":
        continue
    if job.get("engines") != {"A": "vllm-0.33.0-mtp4", "B": "vllm-0.33.0-v2-lead-tree5-c4n25-b8704-pc2l16-tva-fmlp-sm-dkv8a-lmhq-ta6av7-llt-sk32-dfa-gu"}:
        continue
    for p in job["pairs"]:
        if p["seed"] != 0:
            continue
        assert p["valid"] and p["same_gpu_as_job_start"] and job["gpu"]["same_gpu"]
        assert p["osl"] == 1024 and job["matrix"] == "backboard-repro-shared"
        m = {s["slot"]: s["metrics"] for s in p["segments"] if s["valid"]}
        rows[p["isl"], p["conc"]].append((p["sequence"], m["A"], m["B"]))

ratios, estimates = [], []
for k, pairs in rows.items():
    assert sorted(p[0] for p in pairs) == ["AB", "BA"]
    r = mean(b["output_throughput"]/a["output_throughput"] for _, a, b in pairs)
    values = [mean(p[i][metric] for p in pairs) for metric in ("output_throughput", "p90_ttft_ms") for i in (1, 2)]
    assert r > 1 and values[2] > values[3]
    ratios.append(r)
    estimates.append(r * base[k] / vendor[k])
    print(k, *[round(v, 3) for v in (*values, r, estimates[-1])])
assert len(rows) == 8
print("Geometric means vs MTP and estimated vs Backboard", geometric_mean(ratios), geometric_mean(estimates))

for metric in ("p90_e2el_ms", "p99_e2el_ms", "p99_ttft_ms", "p99_tpot_ms"):
    changes = [100 * (1 - mean(b[metric] for _, a, b in pairs) /
                      mean(a[metric] for _, a, b in pairs)) for pairs in rows.values()]
    print(metric, "reduction %", [round(x, 1) for x in changes])
