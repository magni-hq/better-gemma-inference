# Run report: `20261124T064928Z-vllm-0.33.0-v2-lead-tree5-c4n25-b8704-pc2l16-tva-fmlp-sm-dkv8a-lmhq-fe-ls-lt-rtx-pro-6000-sex1-328d6b05-7bd9`

## Identity

- engine config: `vllm-0.33.0-v2-lead-tree5-c4n25-b8704-pc2l16-tva-fmlp-sm-dkv8a-lmhq-fe-ls-lt` (vllm 0.33.0)
- config hash: `328d6b05014d`
- hardware: `RTX-PRO-6000-SEx1`; exact article hardware: **True**
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition / power limit 600.00 W / driver 620.70.06
- git: `89c61e374dcb455ccfdd407b27eb6a373f79cd6d` dirty=False
- point-runs: 1 total, 1 valid

<details><summary>server argv</summary>

```
vllm serve google/gemma-4-12B-it --revision 43c9d014b231474fa7212dbb48a762566c2b255d --tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.83 --no-enable-prefix-caching --no-async-scheduling --speculative-config {"method":"mtp","model":"google/gemma-4-12B-it-assistant","revision":"3b0b0a4a3b31b5556516329227fb55f275c23c9f","num_speculative_tokens":64,"num_speculative_tokens_per_batch_size":[[1,1,64],[2,2,45],[3,4,25],[5,15,8],[16,16,10],[17,32,8],[33,4096,4]],"use_local_argmax_reduction":true} --max-num-batched-tokens 8704 --disable-uvicorn-access-log --host 0.0.0.0 --port 8000
```
</details>

## Throughput vs concurrency

Mean over valid seeds/trials in this run; CI = Student-t 95 % across runs (needs n ≥ 2). Little's-law column is a within-run diagnostic from per-request logs.

| dataset | ISL | conc | n | output tok/s | 95% CI | tok/s/user | Little's-law tok/s (gap) |
|---|---:|---:|---:|---:|---|---:|---|
| random | 1024 | 4 | 1 | 984.7 | n<2 | 263.3 | 1024 (+4.0%) |

![throughput vs concurrency](throughput.svg)

## Latency (ms, mean over runs of each run's statistic)

| dataset | ISL | conc | TTFT mean | TTFT p90 | TTFT p99 | TPOT mean | TPOT p99 | E2EL mean | E2EL p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 1024 | 4 | 109.2 | 116.5 | 270.8 | 3.798 | 5.767 | 3585 | 5481 |

## Speculative decoding acceptance & resources

| dataset | ISL | conc | acceptance length | peak GPU MiB | mean GPU W |
|---|---:|---:|---:|---:|---:|
| random | 1024 | 4 | 8.062 | 85274 | 362 |

## Effective engine configuration (parsed from server logs)

| attention backend | spec algorithm | KV-cache tokens | max running requests | seen in |
|---|---|---:|---:|---|
| AttentionBackendEnum.TRITON_ATTN | not measured | 1,677,119 | not measured | 1 point-run(s) |

## Comparison with article baselines

Config role: **variant**, admissibility class **b** (DECISIONS D-011). Variants are not compared with the article's open baselines.
Variant run: see `g4bench analyze` (results/summary/comparison.csv) for the comparison with Backboard's reported numbers, labelled by admissibility class.

## Gap attribution (first-order; acceptance vs step speed)

Not computed: needs exact article hardware and a vLLM/SGLang run.

## Correctness gate

Known-answer probes: 8/8 — PASS
Greedy equivalence: not measured

## Invalid / skipped point-runs

None.
