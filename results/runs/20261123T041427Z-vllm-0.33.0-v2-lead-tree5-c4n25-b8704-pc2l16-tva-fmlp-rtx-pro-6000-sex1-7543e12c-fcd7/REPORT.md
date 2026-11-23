# Run report: `20261123T041427Z-vllm-0.33.0-v2-lead-tree5-c4n25-b8704-pc2l16-tva-fmlp-rtx-pro-6000-sex1-7543e12c-fcd7`

> **PROFILED RUN (torch profiler enabled).** Benchmark numbers include profiler overhead; see `points/*/profile_summary.md`. Not compared with the article.

## Identity

- engine config: `vllm-0.33.0-v2-lead-tree5-c4n25-b8704-pc2l16-tva-fmlp` (vllm 0.33.0)
- config hash: `7543e12c64a6`
- hardware: `RTX-PRO-6000-SEx1`; exact article hardware: **True**
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition / power limit 600.00 W / driver 620.70.06
- git: `d32071db25fd2e901f0b0e5ba13675a274c4b19f` dirty=False
- point-runs: 1 total, 1 valid

<details><summary>server argv</summary>

```
vllm serve google/gemma-4-12B-it --revision 43c9d014b231474fa7212dbb48a762566c2b255d --tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.90 --no-enable-prefix-caching --no-async-scheduling --speculative-config {"method":"mtp","model":"google/gemma-4-12B-it-assistant","revision":"3b0b0a4a3b31b5556516329227fb55f275c23c9f","num_speculative_tokens":64,"num_speculative_tokens_per_batch_size":[[1,1,64],[2,2,45],[3,4,25],[5,15,8],[16,16,10],[17,32,8],[33,4096,4]],"use_local_argmax_reduction":true} --max-num-batched-tokens 8704 --host 0.0.0.0 --port 8000 --profiler-config {"profiler":"torch","torch_profiler_dir":"/__modal/volumes/vo-vj6F1MxmD3X0PsdDlgXrq0/runs/20261123T041427Z-vllm-0.33.0-v2-lead-tree5-c4n25-b8704-pc2l16-tva-fmlp-rtx-pro-6000-sex1-7543e12c-fcd7/points/isl1024-osl1024-c16-s0-t0/torch_trace","torch_profiler_activities":["CPU","CUDA"],"torch_profiler_with_stack":true,"torch_profiler_use_gzip":true,"torch_profiler_dump_cuda_time_total":false,"ignore_frontend":true}
```
</details>

## Throughput vs concurrency

Mean over valid seeds/trials in this run; CI = Student-t 95 % across runs (needs n ≥ 2). Little's-law column is a within-run diagnostic from per-request logs.

| dataset | ISL | conc | n | output tok/s | 95% CI | tok/s/user | Little's-law tok/s (gap) |
|---|---:|---:|---:|---:|---|---:|---|
| random | 1024 | 16 | 1 | 2103 | n<2 | 138.5 | 2160 (+2.7%) |

![throughput vs concurrency](throughput.svg)

## Latency (ms, mean over runs of each run's statistic)

| dataset | ISL | conc | TTFT mean | TTFT p90 | TTFT p99 | TPOT mean | TPOT p99 | E2EL mean | E2EL p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 1024 | 16 | 172.5 | 218 | 993.6 | 7.219 | 19.33 | 6789 | 1.825e+04 |

## Speculative decoding acceptance & resources

| dataset | ISL | conc | acceptance length | peak GPU MiB | mean GPU W |
|---|---:|---:|---:|---:|---:|
| random | 1024 | 16 | 6.357 | 86640 | 388 |

## Effective engine configuration (parsed from server logs)

| attention backend | spec algorithm | KV-cache tokens | max running requests | seen in |
|---|---|---:|---:|---|
| AttentionBackendEnum.TRITON_ATTN | not measured | 1,963,455 | not measured | 1 point-run(s) |

## Comparison with article baselines

Config role: **variant**, admissibility class **b** (DECISIONS D-011). Variants are not compared with the article's open baselines.
Not compared: profiled run (torch profiler overhead).

## Gap attribution (first-order; acceptance vs step speed)

Not computed: needs exact article hardware and a vLLM/SGLang run.

## Correctness gate

Known-answer probes: 8/8 — PASS
Greedy equivalence: not measured

## Invalid / skipped point-runs

None.
