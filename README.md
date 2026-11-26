# better-gemma-inference

**Stock vLLM 0.33.0, a tuned config and patches on one GPU, chasing Backboard's revised Gemma 4 12B engine.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![vLLM 0.33.0](https://img.shields.io/badge/vLLM-0.33.0-30a2ff.svg)](https://github.com/vllm-project/vllm/releases/tag/v0.33.0)
[![GPU: RTX PRO 6000 Blackwell](https://img.shields.io/badge/GPU-RTX%20PRO%206000%20Blackwell-76b900.svg)](#setup)

[v2 results](#v2-results) · [v1 results](#v1-results) · [What we changed](#what-we-changed) · [Reproduce](#reproduce) · [How we measured](#how-we-measured) · [Decision log](docs/DECISIONS.md)

Backboard's [Gemma 4 12B benchmark](https://backboard.io/blog/gemma-4-12b-vllm-sglang-inference) (2026-11-09)
showed its engine beating vLLM and SGLang everywhere. Our first round, [gemma4-inference](https://github.com/amw720386/gemma4-inference),
tuned and patched stock vLLM until it matched or beat those numbers: +5.4% throughput (geometric mean) and lower p90
TTFT at 7 of 8 workloads. Backboard then shipped a new engine version,
[Gemma 4 Revisited](https://backboard.io/blog/gemma-4-revisited) (2026-11-18). This repository continues from v1 with
full history and targets the new numbers.

## v2 results

Against Backboard's 2026-11-18 numbers ([`configs/targets/backboard-2026-11-18.json`](configs/targets/backboard-2026-11-18.json)).
One config for all eight workloads, [`…-tva-fmlp-sm-dkv8a-lmhq-ta6av7-llt-sk32-dfa-gu`](configs/engines/vllm-0.33.0-v2-lead-tree5-c4n25-b8704-pc2l16-tva-fmlp-sm-dkv8a-lmhq-ta6av7-llt-sk32-dfa-gu.yaml),
with no scheduling tricks that depend on the benchmark's closed loop ([D-134](docs/DECISIONS.md)).

| Workload<br><sub>input × conc.</sub> | Backboard<br><sub>tok/s</sub> | Ours²<br><sub>tok/s</sub> | Throughput<br><sub>vs Backboard</sub> | v1<br><sub>tok/s</sub> | Backboard<br><sub>p90 TTFT ms</sub> | Ours³<br><sub>p90 TTFT ms</sub> |
|---|---:|---:|---:|---:|---:|---:|
| 1K × 1  | 314.1  | 364  | **1.16×** | 231  | 70.6   | 77   |
| 1K × 4  | 968.7  | 1054 | **1.09×** | 816  | 80.4   | 158  |
| 1K × 16 | 2636.7 | 2681 | **1.02×** | 2214 | 169.3  | 221  |
| 1K × 64 | 4246.7 | 4252 | **1.00×** | 3901 | 367.5  | **346** |
| 8K × 1  | 264.4  | 276  | **1.04×** | 203  | 501.7  | **498** |
| 8K × 4  | 616.0  | 669  | **1.09×** | 528  | 565.8  | 601  |
| 8K × 16 | 1138.5 | 1147 | **1.01×** | 999  | 1040.0 | 1300 |
| 8K × 64 | 1333.8 | 1399 | **1.05×** | 1256 | 2040.3 | 2539 |

Faster than Backboard's new engine at all eight workloads (geometric mean 1.06×), and up to 1.58× v1.⁴

² Same-GPU speed-up over the article's vLLM recipe × the article's published vLLM figure, seed 0, two interleaved pairs
per workload ([D-162](docs/DECISIONS.md)); the article's 8K × 4 is a mean of three seeds. Differences of 1–2% are within
run-to-run and seed variation, so 1K × 64 (+0.1%) and 8K × 16 (+0.8%) are on par rather than clearly ahead.
³ Measured in the same runs, not normalized; mean of two runs. Ours is lower at 1K × 64 and 8K × 1, Backboard's at the other six; ours swings between runs at
concurrency ≥ 4.
⁴ The benchmark asks for a fixed output length (`--ignore-eos`), and most outputs start repeating themselves about a quarter of
the way in. Repeated text is easier to draft, so any speculative engine, ours included, scores higher here than on answers that
stop on their own ([D-159](docs/DECISIONS.md)). We do not draft from the output's own repeats.

### What v2 added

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

Against Backboard's 2026-11-09 numbers. One frozen config, [`vllm-0.33.0-best-e8-pfa2-sync-hybtok`](configs/engines/vllm-0.33.0-best-e8-pfa2-sync-hybtok.yaml),
for all eight workloads.

| Workload<br><sub>input × conc.</sub> | Backboard<br><sub>tok/s</sub> | Ours¹<br><sub>tok/s</sub> | Throughput<br><sub>speed-up</sub> | Backboard<br><sub>p90 TTFT ms</sub> | Ours<br><sub>p90 TTFT ms</sub> | TTFT<br><sub>speed-up</sub> |
|---|---:|---:|---:|---:|---:|---:|
| 1K × 1  | 204  | 231  | **1.14×** | 85   | 81   | **1.05×** |
| 1K × 4  | 779  | 816  | **1.05×** | 176  | 152  | **1.16×** |
| 1K × 16 | 2082 | 2214 | **1.06×** | 245  | 218  | **1.12×** |
| 1K × 64 | 3822 | 3901 | **1.02×** | 547  | 510  | **1.07×** |
| 8K × 1  | 179  | 203  | **1.14×** | 549  | 552  | 0.99×     |
| 8K × 4  | 530  | 528  | 1.00×     | 724  | 656  | **1.10×** |
| 8K × 16 | 962  | 999  | **1.04×** | 1537 | 1327 | **1.16×** |
| 8K × 64 | 1254 | 1256 | 1.00×     | 3102 | 3005 | **1.03×** |

Gemma 4 12B-it BF16 + MTP draft, 1024 output tokens, InferenceX client, as in the article. p99 TPOT and p99
end-to-end latency per workload: [`results/summary/SUMMARY.md`](results/summary/SUMMARY.md).

¹ Same-GPU speed-up over the article's vLLM recipe × the article's published vLLM figure; see [Notes](#notes).

## What we changed

v1 changes, all still in the v2 config. Configuration alone reaches 97.7% of Backboard ([config only, no patches](configs/engines/vllm-0.33.0-best-e6b.yaml)).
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
- **Client:** [InferenceX](https://github.com/SemiAnalysisAI/InferenceX) `bench_serving` ([vendored](third_party/inferencex/)
  @ `0b991451`): random prompts of 1K or 8K tokens, 1024 output tokens, concurrency 1 / 4 / 16 / 64, 10 requests per
  unit of concurrency.

## Reproduce

```bash
scripts/setup.sh                    # venv, pinned-revision and engine-flag checks
g4bench modal prefetch --execute    # pinned weights into a Modal Volume

# The headline table: article recipe (A) vs final config (B), interleaved on one GPU, one job per workload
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

- **Same-GPU A/B pairs.** Cloud GPUs of one SKU vary 5–15%, so every number is a pair: the article's vLLM recipe
  and our config on one GPU, interleaved ABBA / BAAB. Pairs at one workload agree within 0.1–1% (3% at 8K × 4). All pair
  results: [`results/pairs/`](results/pairs/).
- **Baselines reproduced first.** The article's vLLM recipe lands within +0.9% to +3.1% of its published throughput
  at all 8 workloads; its SGLang recipe runs 7–17% faster than published (below).
- **Adoption rules written before each run**, and configs tuned on seed 0 then confirmed on held-out seeds 1 and 2.
- **Held-out batch sizes.** At concurrencies never used for tuning (8, 32, 48) the final config runs 1.07–1.28×
  the article recipe, on the curve through the tuned points ([D-072](docs/DECISIONS.md)).
- **Outputs checked.** Every config is compared with a greedy, no-speculation BF16 reference on 8 prompts up to
  7.9K tokens; the only divergences, the article's recipe included, are near-ties between the top two tokens.

<details>
<summary>Baseline reproduction (output tok/s, seed 0)</summary>

| Workload | vLLM ours | vLLM article | Δ | SGLang ours | SGLang article | Δ |
|---|---:|---:|---:|---:|---:|---:|
| 1K × 1 | 190.4 | 186.8 | +1.9% | 136.9 | 122.6 | +11.7% |
| 1K × 4 | 655.0 | 649.0 | +0.9% | 499.1 | 456.8 | +9.3% |
| 1K × 16 | 1905 | 1861 | +2.4% | 1299 | 1122 | +15.8% |
| 1K × 64 | 3668 | 3634 | +0.9% | 2039 | 1750 | +16.5% |
| 8K × 1 | 164.6 | 159.6 | +3.1% | 89.4 | 82.5 | +8.4% |
| 8K × 4 | 402.6 | 395.7 | +1.8% | 287.9 | 269.5 | +6.8% |
| 8K × 16 | 801.9 | 794.5 | +0.9% | 587.5 | 533.7 | +10.1% |
| 8K × 64 | 1095 | 1079 | +1.5% | 728.6 | 673.6 | +8.2% |

Recipes as in the article: vLLM MTP with 4 draft tokens; SGLang NEXTN with 5 steps / 6 tokens.
</details>

### Notes

- Backboard's engine is not public, so throughput is normalized through the article's vLLM figure (¹); TTFT is
  measured directly.
- p99 TPOT trails Backboard at 8K × 4 (11.3 vs 10.3 ms), 8K × 16 and 8K × 64 (+4%); the config favours TTFT there.
- p90 TTFT at concurrency ≥ 4 is dominated by the first burst of simultaneous requests; median TTFT is 16–26% below
  the article recipe's at every workload.
- Prompts are random tokens with range ratio 0.8 and ignore-EOS, following InferenceX.

## Repository layout

```
configs/engines/        engine configs: the article's recipes and every experiment
configs/targets/        the article's published numbers, transcribed and test-checked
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
Gluon, [fastokens](https://pypi.org/project/fastokens/) and [Modal](https://modal.com). Thanks to Backboard for
publishing detailed numbers to compare against.

## Citation

```bibtex
@misc{better-gemma-inference,
  title  = {better-gemma-inference: Open-source vLLM against Backboard's Gemma 4 12B serving numbers},
  author = {Wajibu, Ahamed Mohamed},
  year   = {2026},
  url    = {https://github.com/amw720386/better-gemma-inference}
}
```

## License

[MIT](LICENSE). `third_party/inferencex` keeps its Apache-2.0 license.
