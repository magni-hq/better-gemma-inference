# Natural stopping on GSM8K

Plan frozen before GPU runs. Use the first 512 unique training questions for tuning, then 1,024 disjoint test questions at both loads. Seed 42. Request a brief explanation and a final numeric answer after ####. Temperature zero, normal EOS, maximum 1,024 tokens. Score the final marked number with exact decimal equality, counting missing markers, errors, truncations and repeated 64-word spans as failures. Keep all requests in throughput and latency. Report truncation and repetition separately.

At 256 clients compare vLLM MTP4 vs MTP2 and v2 vs four drafts above 32 active requests without adaptive verification. Select within each pair by correct answers per wall second among settings within one percentage point of the better accuracy. Compare frozen selections on the same GPU in both orders per load. Compare against the incumbent separately if replaced. The shorter draft may help when acceptance is lower.

For each test load and order, require a one-sided lower confidence bound above −2 percentage points for candidate minus baseline accuracy. Use exact binomial bounds on paired wins and losses with Bonferroni correction across both tails, orders and loads (family error 5%). Same questions across orders and loads count once per comparison. This tests task-specific noninferiority, not text identity. Report throughput and correct answers/s separately, disclosing regression, repetition, caps and greedy-reference mismatches. No live policy switching.
Training amendment before validation. Original v2 crashed in adaptive verification. Compare K4 and K6 without that feature using the original training selection rule. No incumbent gain can be established against a crashed server.
Frozen before testing: stock MTP4 vs natural K4. Training comparisons 50ac and 874b.

## Results

The original v2 adaptive verifier hit an assertion in vLLM's chunked rejection sampler during training (pair caa0, all 512 v2 requests failed). Its throughput is excluded. The [natural K4 configuration](../configs/engines/vllm-0.33.0-natural-k4.yaml) disables adaptive verification and uses four drafts above 32 active requests. It retains v2's low-load settings. On training questions, K4 achieved 30.66 correct answers/s against K6's 29.58. Stock MTP4 achieved 24.60 against MTP2's 23.11. Those are separate tuning pairs.

In the table, A is vLLM 0.33.0 MTP4 and B is natural K4. Numbers always read A → B. Each load used a single RTX PRO 6000 Blackwell Server Edition. The measured durations exclude warmup and model startup. No runtime switching was tested.

| Clients | Order | Correct out of 1,024 | Correct/s | Output tokens/s | P99 completion (s) | Accuracy difference lower bound (pp) |
|---|---|---|---|---|---|---|
| 256 | AB | 976 → 978 | 29.42 → 34.54 | 6,057 → 7,057 | 13.83 → 13.13 | −0.66 |
| 256 | BA | 979 → 976 | 32.54 → 34.36 | 6,624 → 7,051 | 13.39 → 13.06 | −1.19 |
| 512 | AB | 977 → 976 | 32.87 → 33.73 | 6,729 → 6,915 | 24.64 → 22.64 | −0.87 |
| 512 | BA | 977 → 977 | 32.23 → 36.08 | 6,583 → 7,352 | 23.98 → 22.19 | −0.70 |

The geometric mean of four paired ratios was +9.2% for correct answers/s and +9.2% for output throughput. Individual correct/s gains ranged from 2.6% to 17.4%. Two orders per load are insufficient for a precise estimate of performance variance. P99 first token and completion fell in every pair. Calls were closed-loop bursts with four or two measured requests per client. These are short math prompts averaging 93.4 input tokens with roughly 195 output tokens. They do not test long context, sustained arrivals or general conversation.

Mean accuracy across the four passes over the same 1,024 questions was 95.43% for MTP4 and 95.39% for K4. All four simultaneous lower bounds cleared −2 points under the paired binomial sampling model. This is evidence for noninferiority on this task, conditional on these runs. It does not establish that answers are identical or that explanations are correct. Both engines passed all eight basic probes and failed strict greedy reference equality. Only 721–731 of 1,024 texts matched each other exactly per comparison. Each engine hit the output cap once across 4,096 completions. No repeated 64-word span was detected. Shorter repetitions are possible. No request failed on validation.

## Reproduce

Use the repository's pinned environment and install SciPy for analysis. The [source dataset](https://github.com/openai/grade-school-math) hashes and prompt format are pinned in the preparation script. Only the prompt is sent to the serving API. Grade from the recorded responses. GPU commands below print plans unless you append `--execute` with monitored capacity. The validation pair IDs end in e5eb and b228.

```bash
python scripts/natural-data.py
bash scripts/natural-pair.sh stock 256 1
bash scripts/natural-pair.sh repair 256 1
for c in 256 512; do
  bash scripts/natural-pair.sh test "$c" 2 vllm-0.33.0-mtp4 vllm-0.33.0-natural-k4
done
python scripts/natural-score.py results/pairs/20261225T083233Z-*/paired.json
python scripts/natural-score.py results/pairs/20261225T083235Z-*/paired.json
curl -fsSL https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl -o /tmp/gemma-gsm-test.jsonl
python scripts/natural-audit.py /tmp/gemma-gsm-test.jsonl results/natural/c256.json results/natural/c512.json
```

[256-client records](../results/natural/c256.json) · [512-client records](../results/natural/c512.json)
