#!/bin/bash
set -eu
case "$1" in 1024x256|8192x256|1024x512|8192x512) ;; *) exit 2;; esac
matrix=gemma-highload
if [[ "$1" = 8192x* ]]; then matrix=gemma-highload-long; fi
exec .venv/bin/g4bench modal pair --a vllm-0.33.0-mtp4 --b vllm-0.33.0-v2-lead-tree5-c4n25-b8704-pc2l16-tva-fmlp-sm-dkv8a-lmhq-ta6av7-llt-sk32-dfa-gu --matrix "$matrix" --only "$1" --repeats 1 --max-usd 8 "${@:2}"
