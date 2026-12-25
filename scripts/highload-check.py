"""Validate each returned high-load pair before proceeding."""
import json
import sys
from pathlib import Path

key = sys.argv[1]
paths = sorted(Path("results/pairs").glob("20*/paired.json"), reverse=True)
for path in paths:
    j = json.loads(path.read_text())
    if not j["matrix"].startswith("gemma-highload") or j["pairs"][0]["key"] != key:
        continue
    p, = j["pairs"]
    assert j["exact_hardware"] and j["gpu"]["same_gpu"] and p["valid"] and p["same_gpu_as_job_start"], path
    assert j["engines"]["A"] == "vllm-0.33.0-mtp4" and j["engines"]["B"].endswith("-sk32-dfa-gu")
    m = {s["slot"]: s["metrics"] for s in p["segments"] if s["valid"]}
    print(path)
    for metric in ("output_throughput","p90_ttft_ms","p99_ttft_ms","p99_e2el_ms","p99_tpot_ms"):
        a,b = (m[k][metric] for k in "AB")
        print(metric, "MTP4", a, "v2", b, "change %", round(100*(b/a-1),2))
    break
else:
    sys.exit("Missing pair "+key)
