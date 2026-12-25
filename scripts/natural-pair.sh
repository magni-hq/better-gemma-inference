#!/bin/bash
set -euo pipefail
export MAGSYS_CAMPAIGN=gemma-natural
cd "$(dirname "$0")/.."
v2=$(basename configs/engines/*-dfa-gu.yaml .yaml)
case "$1" in
stock) a=vllm-0.33.0-mtp4; b=vllm-0.33.0-mtp2;;
patch) a=$v2; b=vllm-0.33.0-natural-k4;;
repair) a=vllm-0.33.0-natural-k4; b=vllm-0.33.0-natural-k6;;
test) a=$4; b=$5;;
*) exit 2;;
esac
matrix=gsm-natural-train-$2
repeats=$3
if [[ $1 == test ]]; then
    matrix=gsm-natural-test-$2
    shift 5
else
    shift 3
fi
exec .venv/bin/g4bench modal pair --a "$a" --b "$b" --matrix "$matrix" --repeats "$repeats" --max-usd 6 "$@"
