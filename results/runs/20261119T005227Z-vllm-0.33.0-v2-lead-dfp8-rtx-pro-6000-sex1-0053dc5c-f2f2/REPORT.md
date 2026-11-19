# Run report: `20261119T005227Z-vllm-0.33.0-v2-lead-dfp8-rtx-pro-6000-sex1-0053dc5c-f2f2`

> **NOT MEASURED:** this run has no valid point-runs.

## Identity

- engine config: `vllm-0.33.0-v2-lead-dfp8` (vllm 0.33.0)
- config hash: `0053dc5c0b2e`
- hardware: `RTX-PRO-6000-SEx1`; exact article hardware: **True**
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition / power limit 600.00 W / driver 610.57.04
- git: `a2292560a8b3463dde4e735e9e46791c6a2bb5a6` dirty=False
- point-runs: 2 total, 0 valid

<details><summary>server argv</summary>

```
vllm serve google/gemma-4-12B-it --revision 43c9d014b231474fa7212dbb48a762566c2b255d --tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.90 --no-enable-prefix-caching --no-async-scheduling --speculative-config {"method":"mtp","model":"google/gemma-4-12B-it-assistant","revision":"3b0b0a4a3b31b5556516329227fb55f275c23c9f","num_speculative_tokens":12,"num_speculative_tokens_per_batch_size":[[1,4,12],[5,32,8],[33,4096,4]],"use_local_argmax_reduction":true} --max-num-batched-tokens 8192 --host 0.0.0.0 --port 8000
```
</details>

## Throughput vs concurrency

Mean over valid seeds/trials in this run; CI = Student-t 95 % across runs (needs n ≥ 2). Little's-law column is a within-run diagnostic from per-request logs.

| dataset | ISL | conc | n | output tok/s | 95% CI | tok/s/user | Little's-law tok/s (gap) |
|---|---:|---:|---:|---:|---|---:|---|
| – | – | – | 0 | not measured | – | not measured | not measured |

![throughput vs concurrency](throughput.svg)

## Latency (ms, mean over runs of each run's statistic)

| dataset | ISL | conc | TTFT mean | TTFT p90 | TTFT p99 | TPOT mean | TPOT p99 | E2EL mean | E2EL p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## Speculative decoding acceptance & resources

| dataset | ISL | conc | acceptance length | peak GPU MiB | mean GPU W |
|---|---:|---:|---:|---:|---:|

## Effective engine configuration (parsed from server logs)

| attention backend | spec algorithm | KV-cache tokens | max running requests | seen in |
|---|---|---:|---:|---|
| not measured | not measured | not measured | not measured | – |

## Comparison with article baselines

Config role: **variant**, admissibility class **b** (DECISIONS D-011). Variants are not compared with the article's open baselines.
Variant run: see `g4bench analyze` (results/summary/comparison.csv) for the comparison with Backboard's reported numbers, labelled by admissibility class.

## Gap attribution (first-order; acceptance vs step speed)

Not computed: needs exact article hardware and a vLLM/SGLang run.

## Correctness gate

not measured (no correctness.json)

## Invalid / skipped point-runs

- `isl1024-osl1024-c1-s0-t0` status=skipped: server failed: server exited early with code 1; see /results/runs/20261119T005227Z-vllm-0.33.0-v2-lead-dfp8-rtx-pro-6000-sex1-0053dc5c-f2f2/points/isl1024-osl1024-c1-s0-t0/server.log
- `isl1024-osl1024-c1-s0-t1` status=skipped: server failed: server exited early with code 1; see /results/runs/20261119T005227Z-vllm-0.33.0-v2-lead-dfp8-rtx-pro-6000-sex1-0053dc5c-f2f2/points/isl1024-osl1024-c1-s0-t1/server.log
