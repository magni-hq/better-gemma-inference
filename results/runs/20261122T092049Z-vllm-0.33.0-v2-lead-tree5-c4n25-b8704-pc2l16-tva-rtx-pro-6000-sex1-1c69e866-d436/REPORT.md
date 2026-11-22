# Run report: `20261122T092049Z-vllm-0.33.0-v2-lead-tree5-c4n25-b8704-pc2l16-tva-rtx-pro-6000-sex1-1c69e866-d436`

> **PROFILED RUN (torch profiler enabled).** Benchmark numbers include profiler overhead; see `points/*/profile_summary.md`. Not compared with the article.

## Identity

- engine config: `vllm-0.33.0-v2-lead-tree5-c4n25-b8704-pc2l16-tva` (vllm 0.33.0)
- config hash: `1c69e866365b`
- hardware: `RTX-PRO-6000-SEx1`; exact article hardware: **True**
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition / power limit 600.00 W / driver 620.70.06
- git: `44f7afc73d5c64e3e542adf77927be10e92b8bd8` dirty=False
- point-runs: 1 total, 1 valid

<details><summary>server argv</summary>

```
vllm serve google/gemma-4-12B-it --revision 43c9d014b231474fa7212dbb48a762566c2b255d --tensor-parallel-size 1 --dtype bfloat16 --gpu-memory-utilization 0.90 --no-enable-prefix-caching --no-async-scheduling --speculative-config {"method":"mtp","model":"google/gemma-4-12B-it-assistant","revision":"3b0b0a4a3b31b5556516329227fb55f275c23c9f","num_speculative_tokens":64,"num_speculative_tokens_per_batch_size":[[1,1,64],[2,2,45],[3,4,25],[5,15,8],[16,16,10],[17,32,8],[33,4096,4]],"use_local_argmax_reduction":true} --max-num-batched-tokens 8704 --host 0.0.0.0 --port 8000 --profiler-config {"profiler":"torch","torch_profiler_dir":"/__modal/volumes/vo-vj6F1MxmD3X0PsdDlgXrq0/runs/20261122T092049Z-vllm-0.33.0-v2-lead-tree5-c4n25-b8704-pc2l16-tva-rtx-pro-6000-sex1-1c69e866-d436/points/isl1024-osl1024-c4-s0-t0/torch_trace","torch_profiler_activities":["CPU","CUDA"],"torch_profiler_with_stack":false,"torch_profiler_use_gzip":true,"torch_profiler_dump_cuda_time_total":false,"ignore_frontend":true}
```
</details>

## Throughput vs concurrency

Mean over valid seeds/trials in this run; CI = Student-t 95 % across runs (needs n ≥ 2). Little's-law column is a within-run diagnostic from per-request logs.

| dataset | ISL | conc | n | output tok/s | 95% CI | tok/s/user | Little's-law tok/s (gap) |
|---|---:|---:|---:|---:|---|---:|---|
| random | 1024 | 4 | 1 | 819.5 | n<2 | 214.9 | 839.6 (+2.5%) |

![throughput vs concurrency](throughput.svg)

## Latency (ms, mean over runs of each run's statistic)

| dataset | ISL | conc | TTFT mean | TTFT p90 | TTFT p99 | TPOT mean | TPOT p99 | E2EL mean | E2EL p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 1024 | 4 | 118.1 | 151.6 | 255.5 | 4.652 | 11.35 | 4372 | 1.042e+04 |

## Speculative decoding acceptance & resources

| dataset | ISL | conc | acceptance length | peak GPU MiB | mean GPU W |
|---|---:|---:|---:|---:|---:|
| random | 1024 | 4 | 7.793 | 86597 | 316 |

## Effective engine configuration (parsed from server logs)

| attention backend | spec algorithm | KV-cache tokens | max running requests | seen in |
|---|---|---:|---:|---|
| AttentionBackendEnum.TRITON_ATTN | not measured | 1,964,483 | not measured | 1 point-run(s) |

## Comparison with article baselines

Config role: **variant**, admissibility class **b** (DECISIONS D-011). Variants are not compared with the article's open baselines.
Not compared: profiled run (torch profiler overhead).

## Gap attribution (first-order; acceptance vs step speed)

Not computed: needs exact article hardware and a vLLM/SGLang run.

## Correctness gate

Known-answer probes: 8/8 — PASS
Greedy capture: 8 prompts (set b17f5663089c, 256 max tokens, 9.15 s)
greedy equivalence: FAIL 4/8 identical; 4 divergent (4 near-tie <= 0.25 nats, 0 not, 0 unknown), 0 length, 0 error; identical-prefix tokens 0.7332

## Invalid / skipped point-runs

None.
