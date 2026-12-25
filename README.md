# better-gemma-inference

**Gemma 4 12B on one RTX PRO 6000 beat vLLM’s MTP recipe on output throughput and p90 time to first token in 8 of 8 forced-length tests. Throughput averaged 1.52× (geometric mean).**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![vLLM 0.33.0](https://img.shields.io/badge/vLLM-0.33.0-30a2ff.svg)](https://github.com/vllm-project/vllm/releases/tag/v0.33.0)
[![GPU: RTX PRO 6000 Blackwell](https://img.shields.io/badge/GPU-RTX%20PRO%206000%20Blackwell-76b900.svg)](#setup)

[MTP results](#v2-results) · [Backboard](#how-close-is-backboard) · [No speculation](#against-vllm-without-speculation) · [What changed since v1](#what-changed-since-v1) · [v1 results](#v1-results) · [Reproduce](#reproduce) · [How we measured](#how-we-measured) · [Decision log](docs/DECISIONS.md)

We patched vLLM 0.33.0 and ran one configuration on one RTX PRO 6000 Blackwell Server Edition.
Against vLLM's four-token MTP recipe, output throughput rose **17–95%** across 1K and 8K prompts
at 1, 4, 16 and 64 concurrent requests. At 64 concurrent 1K prompts, throughput rose from
3,679 to 4,304 output tokens/s while p90 time to first token fell from 680 to 346 ms.

**Correction to our first post.** We overstated the evidence by calling this the fastest engine.
6.8× was one workload against vLLM with speculation disabled. Both sides below use speculation.
The benchmark forces 819–1,024 output tokens and repetition favors our deeper drafts. These results
do not establish natural conversation speed or a win against every tuned configuration.

## Natural stopping on math questions

The original v2 configuration crashed in adaptive verification on real prompts. For this workload use
[the separate K4 recipe](configs/engines/vllm-0.33.0-natural-k4.yaml). It delivered **9.2% more correct
answers per second** than stock MTP4 across 256 and 512 clients (geometric mean, both run orders).
On 1,024 held-out GSM8K questions, K4 scored 95.39% versus 95.43% across repeated passes. All four
pairs passed our two-percentage-point noninferiority test for final-answer accuracy. The comparison
does not establish general chat quality. [Methods, failure and all four pairs](docs/natural.md).

## v2 results

Same-GPU pairs against vLLM 0.33.0's MTP recipe (4 draft tokens). One config for all eight workloads,
[`…-tva-fmlp-sm-dkv8a-lmhq-ta6av7-llt-sk32-dfa-gu`](configs/engines/vllm-0.33.0-v2-lead-tree5-c4n25-b8704-pc2l16-tva-fmlp-sm-dkv8a-lmhq-ta6av7-llt-sk32-dfa-gu.yaml), with no scheduling tricks that depend on the
benchmark's closed loop ([D-134](docs/DECISIONS.md)).

Table: output tokens per second and p90 time to first token, seed 0, mean of two interleaved pairs per workload. Higher
throughput and lower TTFT are better.

| Workload<br><sub>input × conc.</sub> | vLLM MTP recipe<br><sub>tok/s</sub> | v2<br><sub>tok/s</sub> | v2<br><sub>speed-up</sub> | v1<br><sub>speed-up</sub> | vLLM MTP recipe<br><sub>p90 TTFT ms</sub> | v2<br><sub>p90 TTFT ms</sub> |
|---|---:|---:|---:|---:|---:|---:|
| 1K × 1  | 189.9 | **370.3**  | **1.95×** | 1.24× | 101  | **77**   |
| 1K × 4  | 657.0 | **1066.7** | **1.62×** | 1.26× | 176  | **158**  |
| 1K × 16 | 1879  | **2707**   | **1.44×** | 1.19× | 276  | **221**  |
| 1K × 64 | 3679  | **4304**   | **1.17×** | 1.07× | 680  | **346**  |
| 8K × 1  | 164.6 | **284.7**  | **1.73×** | 1.27× | 651  | **498**  |
| 8K × 4  | 402.9 | **681.3**  | **1.69×** | 1.33× | 1187 | **601**  |
| 8K × 16 | 809.0 | **1168**   | **1.44×** | 1.26× | 1676 | **1300** |
| 8K × 64 | 1103.5 | **1430**   | **1.30×** | 1.16× | 4268 | **2539** |

1.52× the recipe's output throughput as a geometric mean, against 1.22× for v1, with lower p90 TTFT at every workload and a
median TTFT 17–36% lower. Speed-ups are per-pair ratios on one GPU (v1's from its own pairs against the same recipe,
[`results/pairs/`](results/pairs/)). The two pairs agree within 2% at every workload but 8K × 4, where they differ by 6%.

> [!NOTE]
> The benchmark asks for a fixed output length (`--ignore-eos`), and most outputs start repeating themselves about a quarter
> of the way in. Repeated text is easier to draft, so deep speculation scores higher here than on answers that stop on their
> own ([D-159](docs/DECISIONS.md)). We do not draft from the output's own repeats.

### Tail latency

Against MTP4, the mean of the two runs’ p99 completion times fell 3.7–47.3% across the eight workloads.
P99 time to first token fell 5.9–23.0%. Streaming had one exception. At 1K × 64, p99 time per
output token rose 3.5%. These are descriptive per-run percentiles, not pooled estimates.

## 256 and 512 concurrent clients

On December 25 we measured **19.4% more output throughput** across four additional tests
(geometric mean). Both engines completed 10,752 requests each without a request failure.
One RTX PRO 6000 per pair, vLLM 0.33.0 MTP4 first and v2 second, seed 0. Each cell below
shows MTP4 → v2. These are single runs with queueing included, separate from the repeated tests.

| Prompt × clients | Output tok/s | Gain | P99 first token (s) | P99 completion (s) | Exact matches vs reference |
|---|---:|---:|---:|---:|---:|
| 1K × 256 | 3,976 → 4,511 | +13.5% | 42.7 → 37.3 | 82.2 → 65.4 | 6/8 → 4/8 |
| 1K × 512 | 3,960 → 4,504 | +13.7% | 94.6 → 86.2 | 134.6 → 117.3 | 4/8 → 5/8 |
| 8K × 256 | 1,114 → 1,401 | +25.8% | 190.9 → 152.8 | 288.5 → 224.3 | 4/8 → 5/8 |
| 8K × 512 | 1,130 → 1,416 | +25.3% | 385.5 → 312.6 | 480.9 → 380.8 | 4/8 → 5/8 |

Both engines passed all eight basic probes each time. Both failed strict greedy equivalence
against the stored reference. The differences were near ties. Output quality parity remains unverified.
Doubling clients from 256 to 512 added at most 1.1% throughput for v2 and substantially increased wait times.

We used 10 measured requests and two warmups per client at 1K, four and one at 8K to fit the job limit.
The first 1K × 512 baseline exhausted host memory during analysis. We discarded the attempt and
reran both sides after bounding bootstrap memory and omitting an unused interval during normalization.
The model, decoding settings and request generator stayed unchanged.

Run `python3 scripts/highload-check.py 8192x512` to inspect the [paired records](results/pairs/).
Use `bash scripts/highload.sh 8192x512` for a dry run. Substitute any of the four input and client combinations.

## How close is Backboard?

We estimate **1.022×** Backboard's [December 18 figures](configs/targets/backboard-2026-12-18.json)
across eight workloads (geometric mean). That's roughly even. We did not run their engine.

| Input | 1 request | 4 | 16 | 64 |
|---|---:|---:|---:|---:|
| 1K | 1.083× | 1.042× | 1.017× | 0.963× |
| 8K | 0.987× | 1.058× | 1.005× | 1.028× |

Each cell multiplies our mean paired throughput ratio by [Backboard's published vLLM rate](configs/targets/backboard-2026-11-09.json)
and divides by their revised engine rate. Below 1× favors Backboard. Our 8K × 4 result uses seed 0,
while theirs averages three seeds. Hardware variation and run noise can change close rankings.
Run `python3 scripts/audit_gemma.py` to recompute both comparisons from the archived pairs.

## Against vLLM without speculation

Same-GPU pairs against vLLM 0.33.0 with no speculative decoding ([`vllm-0.33.0-nospec`](configs/engines/vllm-0.33.0-nospec.yaml)),
the same config as below, seed 0, two pairs per workload, one in each order ([D-165](docs/DECISIONS.md)).

Table: output tokens per second and p90 time to first token, mean of the two pairs. Higher throughput and lower TTFT are better.

| Workload<br><sub>input × conc.</sub> | vLLM<br><sub>tok/s</sub> | v2<br><sub>tok/s</sub> | v2<br><sub>speed-up</sub> | vLLM<br><sub>p90 TTFT ms</sub> | v2<br><sub>p90 TTFT ms</sub> |
|---|---:|---:|---:|---:|---:|
| 1K × 1  | 54.3 | **367.4** | **6.77×** | 88 | 76 |
| 1K × 4  | 202.3 | **1094** | **5.41×** | 113 | 149 |
| 1K × 16 | 669.7 | **2719** | **4.06×** | 177 | 206 |
| 1K × 64 | 1609 | **4326** | **2.69×** | 341 | 417 |
| 8K × 1  | 52.1 | **292.8** | **5.62×** | 642 | 494 |
| 8K × 4  | 176.9 | **685.0** | **3.87×** | 719 | 818 |
| 8K × 16 | 454.4 | **1165** | **2.56×** | 1417 | 1250 |
| 8K × 64 | 792.6 | **1417** | **1.79×** | 2651 | 2852 |

3.76× as a geometric mean. The two pairs agree within 1% at every workload but 1K × 4 (1.4%) and 8K × 4 (6%).
v2's p90 TTFT is lower than vLLM's at 1K × 1, 8K × 1 and 8K × 16, and 8–32% higher at the other five. On one 1K-token prompt, v2 finished its 906 tokens in 2.24 s and vLLM took 16.72 s.

## What changed since v1

| Change | Kind | Effect |
|---|---|---|
| Deeper chains: 12 draft tokens at 1 request, 8–10 up to 16, 4 above, with [split-K decode attention up to 16 query tokens](src/g4bench/patches/max3d_qlen.py) | config + patch | +13% at 1K × 4, +4% at 8K × 4 ([D-083](docs/DECISIONS.md)) |
| [INT4 draft-head shortlist](src/g4bench/patches/mtp_draft_head_q.py) and [W8A16 draft linears](src/g4bench/patches/mtp_draft_fp8.py) | patch | +4.0% at 1K × 4, +3.7% at 8K × 1 ([D-090](docs/DECISIONS.md), [D-091](docs/DECISIONS.md)) |
| [Prefill attention v4](src/g4bench/patches/prefill_attn_g4.py) with separate K and V tiles | patch | global layers 1.48×, sliding 1.39×; −14 ms p90 TTFT at 8K × 1 |
| [Dynamic speculation trees](src/g4bench/patches/tree_spec.py) (EAGLE-2 style, 64 / 45 / 25 nodes at 1 / 2 / 3–4 requests) with CUDA-graphed draft and verify | patch | +11% at 1K × 1 ([D-118](docs/DECISIONS.md)) |
| [Long-context tree / verify attention kernel](src/g4bench/patches/tree_spec.py) (packed-head split-K, Gluon), so trees pay at 8K too | patch | +10–19% at 8K × 1, +5–11% at 8K × 4 ([D-133](docs/DECISIONS.md)) |
| [At most 2 new prompts per step](src/g4bench/patches/prefill_cap.py) while ≤ 16 requests are in flight, token budget 8704 | patch + config | lower TTFT for request bursts ([D-128](docs/DECISIONS.md)) |
| [Fused gate_up GEMM + GELU·mul](src/g4bench/patches/fused_mlp.py) (CuTe, sm_120): the MLP intermediate never reaches memory | patch | 1.05–1.08× cuBLAS at prefill sizes; +1–3% end to end ([D-136](docs/DECISIONS.md)) |
| [Fused MLP at verify sizes](src/g4bench/patches/fused_mlp.py) (72–192 rows) | patch | +1.7% at 1K × 16 ([D-139](docs/DECISIONS.md)) |
| [FP8 copy of the draft's shared KV](src/g4bench/patches/draft_kv_fp8.py); the target's KV and attention stay BF16 | patch | +3% at 1K × 16 / 64 ([D-140](docs/DECISIONS.md), [D-141](docs/DECISIONS.md)) |
| [Target LM head](src/g4bench/patches/verify_head.py): exact softcap table, certified INT8 scan with BF16 rescoring | patch | head 1.4 → 0.8 ms at 1 logits row ([D-143](docs/DECISIONS.md)) |
| [Last layer on the rows something reads](src/g4bench/patches/last_layer_tail.py): prompt rows whose output nothing uses skip the last layer's attention output and MLP | patch | +1–1.5% at 8K × 16 / 64, +0.5% at 1K × 16 ([D-159](docs/DECISIONS.md)) |
| [Epilogue-tuned fused gate_up + GELU kernel](kernels/cute_gemm/fused_gemm_pp.py) for prefill steps of 3072 rows or more, bit-identical | patch | +1–2% at 8K × 16, +1% at 8K × 64 ([D-162](docs/DECISIONS.md)) |
| [Split-K FP8 draft attention](src/g4bench/patches/draft_attn_fp8_rt.py) for the draft's 4 layers above 4 requests, reading the FP8 KV copy directly | patch | +1–2% at 1K × 16, +0.4–0.8% at 8K × 16 / 64 and 1K × 64 ([D-161](docs/DECISIONS.md)) |
| [Draft depth from recent acceptance](src/g4bench/patches/tree_adapt.py) at 1–4 requests | patch | +12% at 1K × 1, +3–6% at 8K × 1 / 4 and 1K × 4 ([D-149](docs/DECISIONS.md)) |
| [Confidence-ranked verification](src/g4bench/patches/adaptive_verify.py) above 32 requests: draft 7, verify the best 4.5 per request | patch | +3–5% at 1K × 64, +1.5% at 8K × 64 ([D-148](docs/DECISIONS.md)) |

Tried and rejected, with numbers in the decision log: an admission hold and finish staggering that only help
closed-loop clients (D-126–D-134), a DFlash drafter (D-131), a distilled draft (D-124), FP8 draft activations
(D-088) and a draft megakernel (D-111).

## v1 results

One frozen config, [`vllm-0.33.0-best-e8-pfa2-sync-hybtok`](configs/engines/vllm-0.33.0-best-e8-pfa2-sync-hybtok.yaml), for
all eight workloads, in same-GPU pairs against the same recipe.

Table: output tokens per second and p90 time to first token, seed 0, mean of one to four pairs per workload. Higher
throughput and lower TTFT are better.

| Workload<br><sub>input × conc.</sub> | vLLM MTP recipe<br><sub>tok/s</sub> | v1<br><sub>tok/s</sub> | v1<br><sub>speed-up</sub> | vLLM MTP recipe<br><sub>p90 TTFT ms</sub> | v1<br><sub>p90 TTFT ms</sub> |
|---|---:|---:|---:|---:|---:|
| 1K × 1  | 189.8 | **234.9** | **1.24×** | 104  | **81**   |
| 1K × 4  | 651.4 | **819.2** | **1.26×** | 190  | **152**  |
| 1K × 16 | 1890  | **2248**  | **1.19×** | 261  | **218**  |
| 1K × 64 | 3672  | **3942**  | **1.07×** | 686  | **510**  |
| 8K × 1  | 162.3 | **206.8** | **1.27×** | 658  | **552**  |
| 8K × 4  | 400.9 | **534.7** | **1.33×** | 1031 | **656**  |
| 8K × 16 | 800.4 | **1007**  | **1.26×** | 1637 | **1327** |
| 8K × 64 | 1086  | **1264**  | **1.16×** | 5799 | **3005** |

Gemma 4 12B-it BF16 + MTP draft, 819–1,024 output tokens, InferenceX client. p99 TPOT and p99 end-to-end latency per workload:
[`results/summary/SUMMARY.md`](results/summary/SUMMARY.md).

## What v1 changed

All still in the v2 config. Flags alone go part of the way ([config only, no patches](configs/engines/vllm-0.33.0-best-e6b.yaml)).

The patches live in [`src/g4bench/patches/`](src/g4bench/patches/), are applied at image build and each sits behind
its own switch.

| Change | Kind | Effect |
|---|---|---|
| [Custom prefill attention](src/g4bench/patches/prefill_attn_g4.py): a Gluon FlashAttention-2 kernel for sm_120 that packs the 16 query heads sharing each KV head | patch | 8K prefill attention 191 → 73 ms; +4–5% at 8K × 16 / 64 |
| Synchronous scheduling (`--no-async-scheduling`): new requests start one step sooner | config | p90 TTFT −27% at 1K × 16, −25% at 1K × 64 |
| Split-K decode attention for the head-dim-512 layers, [thresholds per layer group](src/g4bench/patches/splitk_per_group.py) | patch | +8.4% at 8K × 4 |
| Deeper speculation: 6 draft tokens up to 32 running requests, 4 above | config | +8% at 8K × 4, +3% at 1K × 64 |
| [FP8 draft-head scan with exact BF16 rescoring](src/g4bench/patches/mtp_draft_head_q.py) of the top 32 | patch | draft head 395 → 210 µs per step, same acceptance |
| [Draft prefill on the last token only](src/g4bench/patches/mtp_draft_prefill_last.py) (the draft shares the target's KV cache) | patch | +2.6% at 8K × 16 |
| [Hybrid tokenizer](src/g4bench/patches/hybrid_tokenizer.py): fastokens to encode, HF tokenizers to decode, identical ids | patch | prompt encode 13.5 → 1.1 ms per 8K prompt |
| cuBLAS 13.10 instead of 13.1 | toolchain | −2 to −3% on every GEMM |

Every change, adopted or rejected, is documented in the [decision log](docs/DECISIONS.md). GEMMs already run at the
hardware limit on this GPU (decode at the weight-read floor, prefill at 400–430 TFLOPS; see [`kernels/`](kernels/)).

## Setup

- **GPU:** 1× NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, 600 W, sm_120) on [Modal](https://modal.com).
- **Engine:** vLLM v0.33.0 (digest-pinned image) plus the patches above; SGLang v0.5.23 for the baseline.
- **Model:** [`google/gemma-4-12B-it`](https://huggingface.co/google/gemma-4-12B-it) in BF16 with the
  [`gemma-4-12B-it-assistant`](https://huggingface.co/google/gemma-4-12B-it-assistant) MTP draft, revisions pinned.
- **Workloads:** the eight from Backboard's [Gemma 4 12B benchmark](https://backboard.io/blog/gemma-4-12b-vllm-sglang-inference)
  (2026-11-09), with its vLLM and SGLang recipes as baselines.
- **Client:** [InferenceX](https://github.com/SemiAnalysisAI/InferenceX) `bench_serving` ([vendored](third_party/inferencex/)
  @ `0b991451`): random prompts up to 1K or 8K tokens, 819–1,024 output tokens, concurrency 1 / 4 / 16 / 64, 10 requests per
  unit of concurrency.

## Reproduce

The [December 25 reports](docs/natural.md) include natural stopping, calibration and a failed configuration.
The [high-load runs](#256-and-512-concurrent-clients) use forced output lengths. The raw InferenceX files
for both studies are under `results/runs/20261225*/points/`. The [data license](data/natural/LICENSE)
applies to the included GSM8K excerpts.

```bash
scripts/setup.sh                    # venv, pinned-revision and engine-flag checks
g4bench modal prefetch --execute    # pinned weights into a Modal Volume

# The headline table: vLLM MTP recipe (A) vs final config (B), interleaved on one GPU, one job per workload
# (workloads are named <input>x<concurrency>; drop --execute to print the plan)
for w in 1024x1 1024x4 1024x16 1024x64 8192x1 8192x4 8192x16 8192x64; do
  g4bench modal pair --a vllm-0.33.0-mtp4 --b vllm-0.33.0-v2-lead-tree5-c4n25-b8704-pc2l16-tva-fmlp-sm-dkv8a-lmhq-ta6av7-llt-sk32-dfa-gu \
      --matrix backboard-repro-shared --only "$w" --repeats 2 --execute
done

g4bench analyze && g4bench claims   # results/ → results/summary/ and docs/CLAIMS.md
```

Modal credentials go in an untracked `.env` (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`).
`g4bench modal selftest --execute` runs the test suite on Linux.

## How we measured

- **Same-GPU A/B pairs.** Cloud GPUs of one SKU vary 5–15%, so every number is a pair: the vLLM MTP recipe and our config on
  one GPU, interleaved ABBA / BAAB. All pair results: [`results/pairs/`](results/pairs/).
- **Baselines reproduced first.** The vLLM recipe lands within +0.9% to +3.1% of the benchmark's published vLLM throughput at
  all 8 workloads, and its SGLang recipe runs 7–17% faster than published (below).
- **Adoption rules written before each run**, and configs tuned on seed 0 then confirmed on held-out seeds 1 and 2.
- **Held-out batch sizes.** At concurrencies never used for tuning (8, 32, 48) the v1 config runs 1.07–1.28× the recipe, on
  the curve through the tuned points ([D-072](docs/DECISIONS.md)).
- **Outputs checked.** Every config is compared with a greedy, no-speculation BF16 reference on 8 prompts up to 7.9K tokens,
  and the only divergences, the recipe's included, are near-ties between the top two tokens.

<details>
<summary>Baseline reproduction (output tok/s, seed 0)</summary>

| Workload | vLLM ours | vLLM published | Δ | SGLang ours | SGLang published | Δ |
|---|---:|---:|---:|---:|---:|---:|
| 1K × 1 | 190.4 | 186.8 | +1.9% | 136.9 | 122.6 | +11.7% |
| 1K × 4 | 655.0 | 649.0 | +0.9% | 499.1 | 456.8 | +9.3% |
| 1K × 16 | 1905 | 1861 | +2.4% | 1299 | 1122 | +15.8% |
| 1K × 64 | 3668 | 3634 | +0.9% | 2039 | 1750 | +16.5% |
| 8K × 1 | 164.6 | 159.6 | +3.1% | 89.4 | 82.5 | +8.4% |
| 8K × 4 | 402.6 | 395.7 | +1.8% | 287.9 | 269.5 | +6.8% |
| 8K × 16 | 801.9 | 794.5 | +0.9% | 587.5 | 533.7 | +10.1% |
| 8K × 64 | 1095 | 1079 | +1.5% | 728.6 | 673.6 | +8.2% |

Recipes as published: vLLM MTP with 4 draft tokens; SGLang NEXTN with 5 steps / 6 tokens.
</details>

### Notes

- p90 TTFT at concurrency ≥ 4 is dominated by the first burst of simultaneous requests, so it swings between runs.
- Prompts are random tokens with range ratio 0.8 and ignore-EOS, following InferenceX.

## Repository layout

```
configs/engines/        engine configs: the baseline recipes and every experiment
configs/targets/        published reference numbers, transcribed and test-checked
src/g4bench/            harness: runner, client, stats, analysis, Modal launcher, vLLM patches (patches/)
kernels/                GPU micro-benchmarks and the prefill-attention kernels
results/pairs/          same-GPU paired comparisons
results/runs/           every measured run: normalized results, server logs, configs
results/summary/        aggregated tables
docs/                   decision log, experiment plan, claims register, sources
```

## Acknowledgements

Built on [vLLM](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang),
[InferenceX](https://github.com/SemiAnalysisAI/InferenceX), [Triton](https://github.com/triton-lang/triton) and
Gluon, [fastokens](https://pypi.org/project/fastokens/) and [Modal](https://modal.com).

## Citation

```bibtex
@misc{better-gemma-inference,
  title  = {better-gemma-inference: Gemma 4 12B serving on vLLM, revisited},
  author = {Wajibu, Ahamed Mohamed},
  year   = {2026},
  url    = {https://github.com/magni-hq/better-gemma-inference}
}
```

## License

[MIT](LICENSE). `third_party/inferencex` keeps its Apache-2.0 license.
