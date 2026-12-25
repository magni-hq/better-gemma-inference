# Run report: `20261225T081158Z-vllm-0.33.0-v2-lead-tree5-c4n25-b8704-pc2l16-tva-fmlp-sm-dkv8a-lmhq-ta6av7-llt-sk32-dfa-gu-rtx-pro-6000-sex1-830bcd92-7127`

> **NOT MEASURED:** this run has no valid point-runs.

## Identity

- engine config: `vllm-0.33.0-v2-lead-tree5-c4n25-b8704-pc2l16-tva-fmlp-sm-dkv8a-lmhq-ta6av7-llt-sk32-dfa-gu` (vllm 0.33.0)
- config hash: `830bcd92cde1`
- hardware: `RTX-PRO-6000-SEx1`; exact article hardware: **True**
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition / power limit 600.00 W / driver 620.70.10
- git: `3120b7959b22d7916881d7d8430c874bbf12d7cd` dirty=True
- point-runs: 1 total, 0 valid

<details><summary>server argv</summary>

```
vllm serve google/gemma-4-12B-it --revision 43c9d014b231474fa7212dbb48a762566c2b255d --tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.83 --no-enable-prefix-caching --no-async-scheduling --speculative-config {"method":"mtp","model":"google/gemma-4-12B-it-assistant","revision":"3b0b0a4a3b31b5556516329227fb55f275c23c9f","num_speculative_tokens":64,"num_speculative_tokens_per_batch_size":[[1,1,63],[2,2,45],[3,4,25],[5,15,8],[16,16,10],[17,32,8],[33,4096,7]],"use_local_argmax_reduction":true} --max-num-batched-tokens 8704 --host 0.0.0.0 --port 8000
```
</details>

## Prompt sets

- `gsm-natural-train`: 512 prompts, digest `022af1c51bba44ca…`, InferenceX-identical: None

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
| AttentionBackendEnum.TRITON_ATTN | not measured | 1,595,256 | not measured | 1 point-run(s) |

## Comparison with article baselines

Config role: **variant**, admissibility class **b** (DECISIONS D-011). Variants are not compared with the article's open baselines.
Variant run: see `g4bench analyze` (results/summary/comparison.csv) for the comparison with Backboard's reported numbers, labelled by admissibility class.

## Gap attribution (first-order; acceptance vs step speed)

Not computed: needs exact article hardware and a vLLM/SGLang run.

## Correctness gate

Known-answer probes: 0/8 — FAIL
Greedy capture: 8 prompts (set b17f5663089c, 256 max tokens, 0.01 s)
greedy equivalence: FAIL 0/8 identical; 0 divergent (0 near-tie <= 0.25 nats, 0 not, 0 unknown), 0 length, 8 error; identical-prefix tokens None

## Invalid / skipped point-runs

- `isl0-osl1024-c256-s42-t0-gsm-natural-train-eos` status=failed: client outcome 'failed'; 512 failed requests; output_throughput=0.0 not positive/finite; mean_ttft_ms=0.0 not positive/finite; mean_tpot_ms=0.0 not positive/finite; p99_e2el_ms=0.0 not positive/finite; client exit code 1
