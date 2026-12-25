#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Pass a local executable that verifies freshness and coverage of GPU monitoring.
: "${GPU_MONITOR_CHECK:?Set GPU_MONITOR_CHECK to the monitoring preflight executable}"
case "${1:-}" in 256|512) ;; *) exit 2;; esac
for input in 1024 8192; do
    key=${input}x$1
    "$GPU_MONITOR_CHECK"
    bash scripts/highload.sh "$key" --execute >"/tmp/gemma-$key.log" 2>&1
    python3 scripts/highload-check.py "$key" | tee "/tmp/gemma-$key.txt"
    test -s "/tmp/gemma-$key.txt"
done
