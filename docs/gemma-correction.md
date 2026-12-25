Our 6.8× Gemma 4 claim was one test with speculation off.

With speculation on both sides, we beat vLLM MTP4 on throughput in 12/12 tests on one RTX PRO 6000.

At 512 clients with 8K prompts, throughput rose 25% and p99 completion fell by 100s.

Forced output lengths.

---

The four new tests at 256 and 512 clients averaged +19.4% throughput (geometric mean). One pair per workload. Both engines completed 10,752 requests each and passed all basic probes. Both missed exact reference matches, so quality parity is unverified.

---

We forced 819–1,024 output tokens. Repetition favors speculation. At 512 clients with 8K prompts, p99 completion still took 381 seconds. Doubling clients from 256 barely moved throughput and increased queueing.

---

Backboard? Roughly tied. Scaling through their published vLLM numbers puts us at 1.02× their revised throughput by geometric mean, ahead in 6 tests and behind in 2. We didn’t run their engine.

https://github.com/magni-hq/better-gemma-inference

## Separate natural-stopping post

How fast does Gemma 4 12B get the right answer?

On 1,024 GSM8K questions with natural stopping, our new recipe delivered 9.2% more correct answers/sec vs vLLM MTP4 across 256 & 512 clients on one RTX PRO 6000.

Accuracy was 95.39% vs 95.43%. We tested both run orders.
