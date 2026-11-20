# Tree speculative decoding for Gemma 4 12B + MTP draft (vLLM 0.33.0, Model Runner V2)

Status: Phase 1 (design, reference math, verify-attention and KV-compaction kernels with benches). Nothing here is
wired into serving yet. Evidence it builds on: D-077, D-079, D-104, D-107, D-109, D-110 in `docs/DECISIONS.md`.

Code of this phase:

| file | what |
|---|---|
| `kernels/tree_spec.py` | tree representation, ancestor bitmask, builders (chain, static side-chain template, EAGLE-2-style), greedy acceptance (scalar + CUDA-graph-friendly batched torch), compaction index math, next draft state |
| `kernels/tree_verify_attn.py` | Triton tree verify attention on vLLM's paged cache + fp32 references |
| `kernels/tree_verify_attn_bench.py` | numerics + timing vs vLLM `unified_attention` on the equivalent chain |
| `kernels/tree_kv_compact.py` | Triton KV compaction over all 48 layers (2 launches) + torch reference |
| `kernels/tree_kv_compact_bench.py` | correctness vs reference + µs per compaction |
| `tests/test_tree_spec.py` | CPU tests (incl. "tree speculation emits exactly the greedy stream") |

## 1. Why trees, and what they must beat

Measured (D-110, 1K × 1, depth-12 chain): 6.2–7.5 accepted drafts per step; when the chain breaks, the target's
token is the draft's rank 2 in ~45 % of cases, rank ≤ 4 ~70 %, rank ≤ 8 ~80 %; the draft's top-1 probability
predicts acceptance strongly. Simulation (chain 7.36 tokens/step): rank-2 sibling at every depth with a 3-token
top-1 side chain under it: +13 % tokens/step (≈ 55–60 nodes); 6-token side chains: +19.5 % (≈ 75–96 nodes).

The costs a tree adds per step, to be measured, not assumed:

* Target verify: 1 + N rows per request instead of 13. The linear layers stay weight-read-bound while the total row
  count is small (D-078: 15.50 ms at M = 7 vs 15.57 ms at M = 14 per forward). At R requests × (1 + N) rows the
  GEMMs turn compute-bound somewhere around a few hundred rows on sm_120 (12 B params × 2 FLOP × M), so the node
  budget must shrink with the batch size (section 9).
* Verify attention: rows × keys × head_dim grows with N. Per forward (8 global + 40 sliding layers), dense FLOPs
  4·T·16·span·D: T = 96 at 8K context ≈ 270 GFLOP (≈ 1 ms at the ~260 TFLOPS our prefill kernels reach, D-099),
  vs a 448 MB K/V read floor ≈ 0.31 ms. So at long context a big tree's attention is compute-bound; at 1K it is
  ≈ 90 GFLOP ≈ 0.35 ms. The bench measures this.
* LM head + logits: R·(1 + N) rows of 262 144 logits (fp32 materialised: 1 MiB per row). Greedy only needs the
  argmax; a fused LM-head → softcap → argmax kernel removes the buffer (Phase 2b).
* Draft: B rows per draft pass instead of 1. Linears and the head scan are flat in M up to 4 (D-105: MLP 103.7 →
  106.6 µs; D-106: head 129.9 → 133.1 µs); attention grows with rows unless packed (section 7). Expect
  ≈ +10–15 % per pass (≈ +0.5 ms per 12-pass step).
* Acceptance + compaction: a few µs (bench).

Go/no-go arithmetic at c = 1: tree tokens/step gain must exceed (verify Δ + draft Δ + LM-head Δ) / step time. With
the estimates above (≈ +5–9 % verify, ≈ +2–3 % draft) the static side-chain trees (+13 to +19.5 %) net ≈ +3–9 %;
dynamic trees must do better to justify themselves. Phase 2 milestone 1 (leaf siblings only, no extra draft rows)
measures the verify side of this equation in serving.

## 2. Today's data flow (chain), vLLM v0.33.0 MRv2

Line numbers are of the tag v0.33.0 files (read from raw.githubusercontent.com).

**Scheduler** (`v1/core/sched/scheduler.py`): knows only token counts. `num_spec_tokens` (297) =
`num_speculative_tokens`; with `num_speculative_tokens_per_batch_size` a dense `dynamic_sd_lookup` (324-328)
picks the per-step draft count by batch size (`num_spec_tokens_to_schedule`, 1710-1714, sent in
`SchedulerOutput`). A running decode request is scheduled with `1 + len(spec_token_ids)` tokens
(`scheduled_spec_decode_tokens`, 1010-1025; placeholders `[-1] * num_spec` when padded, 1309-1330/1579-1582) and KV
slots are allocated for all of them. After the step: `num_rejected = num_draft_tokens - (len(generated) - 1)`,
`num_computed_tokens -= num_rejected` (2346-2364). Sliding-window blocks are freed on the processed (committed)
token basis (`remove_skipped_blocks`, ~3369 / `allocate_slots`).

**Runner, inputs** (`v1/worker/gpu/model_runner.py`, `input_batch.py`, `block_table.py`):
1. `gather_batch_req_state` (1306-1386) orders the batch with `sort_batch_req_ids` (2507): requests with drafts
   first.
2. `prepare_inputs` (1388-1593): `cu_num_logits` = drafts + 1 per request (1424-1439); `query_start_loc`;
   `prepare_pos_seq_lens` (1499; kernel input_batch.py 357-391): **position = num_computed + i**, **seq_len =
   num_computed + q_len**; `combine_sampled_and_draft_tokens` (1510; kernel 415-472): writes the last sampled token
   to the first row and `req_states.draft_tokens[slot, :num_drafts]` (GPU, [max_reqs, num_spec]) to the following
   rows; `logits_indices` = the last `num_logits` rows of each request.
3. `prepare_attn` (1595-1615): `gather_block_tables` (block_table.py 160-211; sliding groups mask blocks wholly
   below the window of the first scheduled token) and `compute_slot_mappings` (229-260, kernel 334-): **slot =
   block_table[pos // bs] · bs + pos % bs from the positions** of step 2, one row per KV-cache group.
4. Forward (`execute_model` 1764-; FULL graph replay 2059 or `self.model(**inputs)` 2097). Per attention layer
   `TritonAttentionImpl.do_kv_cache_update` (triton_attn.py 798-843) writes K/V at the slot mapping, then
   `forward` (579-736) views the cache `[num_blocks, kv_heads, block_size, 2·hs]` as K/V
   `[num_blocks, block_size, kv_heads, hs]` and calls `unified_attention(causal=True, window=(W-1, 0))`.

**Runner, sampling** (`sample_tokens` 2149-2347): `sample` (1633-1718) computes logits for every logits row; with
drafts it calls `RejectionSampler.__call__` (rejection_sampler.py 416; greedy = target argmax vs draft token) →
`sampled_token_ids [R, num_spec + 1]`, `num_sampled` (accepted + 1); `num_rejected = num_logits - num_sampled`
(input_batch.py 517-542). `postprocess_sampled` → `post_update` (566-634): last sampled token, `all_token_ids`,
**`num_computed_tokens += query_len - num_rejected`** (630-633).

**Draft** (`spec_decode/target_dependent_ar/speculator.py`, `gemma4/speculator.py`): `Gemma4Speculator`
(`advance_draft_positions = False`, gemma4 49-53): the draft is Q-only on the target's KV and writes no KV.
`propose` (165-371): `prepare_prefill_inputs` (686-804: `last_token_index = query_start + query_len - num_rejected
- 1`; input ids shifted by one, the bonus token at the last accepted row); draft "prefill" over the target batch
(or one row per request with our `mtp_draft_prefill_last`), sampling `draft_tokens[:, 0]`; then
`prepare_decode_inputs` (807-887: input = draft token, **position fixed** at the last accepted position p,
**seq_len = target_seq_len − num_rejected = p + 1**) and `num_spec − 1` decode passes of one row per request
(`_generate_draft` 634-682 / `update_draft_inputs` 890-994: input = previous draft token, hidden = the draft's own
output hidden). Every draft row is therefore a pure function of (input token, input hidden, position p, target KV
[0, p]) — a recurrent cell over (token, hidden). Drafts go to `req_states.draft_tokens[idx_mapping]`
(model_runner.py 2326) and, as a count, to the scheduler (`DraftTokensHandler`).

**CUDA graphs**: target FULL decode graphs keyed by uniform tokens per request (`decode_query_len = num_spec + 1`,
model_runner.py 439); with dynamic SD a graph per distinct `1 + num_spec` of the schedule (cudagraph_utils.py
274-300). Draft: a prefill graph manager and a decode graph manager of q_len 1 per request.

## 3. Tree representation

Per request per step, T ≤ 128 nodes (`kernels/tree_spec.py`):

* node 0 = root = the last sampled token (today's query row 0; its KV is not in the cache yet); nodes 1..T−1 drafts.
* `parent[i] < i` (topological), `depth[i] = depth[parent[i]] + 1`, distinct tokens among siblings.
* ancestor bitmask: 4 × int32 per node, bit k = node k is an ancestor of i (including i and the root).
* **chain-first order**: nodes 1..D are the draft's top-1 chain (exactly today's chain), the rest breadth-first.
  A chain-prefix acceptance (the common case) then needs no KV moves; the static shapes (section 8) contain
  today's 12-deep chain, so their acceptance length is ≥ the chain's on the same draft.

Device state (Phase 2), persistent and slot-indexed like `req_states.draft_tokens`: `tree_tokens
[max_reqs, NB]` (= the draft-token buffer itself, width NB − 1 = `num_speculative_tokens`), `tree_parent`,
`tree_depth [max_reqs, NB] int32`, `tree_anc [max_reqs, NB, 4] int32`, `tree_n [max_reqs]`. Gathered to batch row
order per step (`idx_mapping`), as vLLM gathers block tables.

## 4. Telling the scheduler and runner about N speculative tokens

No scheduler change: set `num_speculative_tokens = NB − 1` (the largest node budget, e.g. 63 or 95) and use
`num_speculative_tokens_per_batch_size` to pick per batch size: the tree budget where trees are on (c ≤ 4), chain
depths above (12 / 8 / 4 as today). The scheduler then schedules `1 + N` tokens per decode request, allocates KV
slots for all of them and rolls back `num_rejected = N − a`; vLLM's own `post_update` gives
`num_computed += (1 + N) − (N − a) = a + 1`, which is exactly root + accepted path. The runner is in tree mode for a
step iff the step's `num_spec_tokens_to_schedule` equals a configured tree budget (env `G4_TREE_BUDGETS`), so
chain steps above the gate run upstream code unchanged. Dynamic SD makes vLLM capture a FULL decode graph per
`1 + N` value (cudagraph_utils.py 274-300), so tree batches replay graphs like chain batches do.

## 5. Verify inputs: ids, positions, slots

Request with committed context `ctx = num_computed_tokens`, tree of T nodes, query rows `q0 .. q0 + T − 1`:

| | row i |
|---|---|
| input id | `tokens[i]` — unchanged `combine_sampled_and_draft_tokens` (root = last sampled, nodes 1.. from the draft-token buffer) |
| KV slot | from **index position** `ctx + i` — unchanged `compute_slot_mappings` (runs in `prepare_attn` on vLLM's positions) |
| RoPE position | **`ctx + depth[i]`** — a tiny Triton kernel rewrites `input_buffers.positions` rows of tree requests after `prepare_attn` and before the forward |
| seq_len | `ctx + T` (vLLM's, unchanged) |

Slot ≠ position only for in-flight tree nodes; committed tokens always have slot index == position, so every other
vLLM component (sliding-window freeing, block-table masking below the root's window, prefix logic) keeps working on
token indices.

## 6. Target verify attention with a tree mask (`kernels/tree_verify_attn.py`)

Semantics: row i attends to committed keys `j ∈ [0, ctx)` visible iff `W = 0 or (ctx + depth_i) − j < W` (window by
position; causal is implied) and to tree keys `ctx + k` for every ancestor k of i (bitmask). Requires W > T (always:
W = 1024).

Kernel: grid `(row blocks × dv blocks, splits, R × KV heads)`. Rows are GQA-packed node-major (row = node·G + g):
global layers G = 16 (one KV head: a 32-row block = 2 nodes × 16 heads), sliding G = 2 (32 rows = 16 nodes × 2
heads). Each K/V tile is gathered once per program through the block table and serves BLOCK_M/G nodes × G heads;
row blocks of the same (request, head, split) are adjacent in the grid, so further row blocks re-read the tile from
L2 (DRAM traffic ≈ once). Context part = flash-decoding split-K over `[lo, ctx)` with `lo = ctx + min_depth − W + 1`
(sliding); tree part = ≤ 128 keys with the bitmask, a few tiles. DIRECT mode (1 split) does both and writes the
output; SPLIT mode gives the tree keys their own split and merges (acc, m, l) partials with a log-sum-exp kernel.
fp32 accumulation, exp2 online softmax, P cast to BF16 for PV — the same arithmetic class as vLLM's kernel.

Split rule (`choose_num_splits`): enough programs for ~2 × SMs, but ≥ 2 × padded rows context tokens per split,
because the fp32 partials (rows × D × 4 B per split) would otherwise exceed the K/V bytes read: a 96-node global
row block set is 1536 rows × 512 × 4 B = 3 MiB per split. Big trees therefore run DIRECT (their row blocks fill the
GPU anyway); the 13-node chain at 8K splits 8–16 ways like vLLM's 3D path.

Variants (bench sweeps all): global `g_m32_n32_d512` (Q in registers, full head dim), `g_m16_n32_d512` (vLLM-like
1-node packing, control), `g_m64_n32_dv256` (dv split, QK recomputed ×2), `g_m64_n16_dv512`; sliding
`s_m32_n32_d256`, `s_m64_n32_d256`, `s_m16_n32_d256`, `s_m64_n64_d256`. sm_120 has ≤ 99 KB shared memory per block
and no wgmma, so tiles stay small (mma.sync via `tl.dot`).

Graph safety: grid depends only on (R, max_nodes, variant, splits); programs past `T_r · G` exit; per-request
values read on device. Engine routing (Phase 2) as `prefill_attn_g4` does: a `g4_tree` field in
`TritonAttentionMetadata`, set in `build()` for tree batches; `forward()` calls `tree_verify_attention` instead of
`unified_attention` for the target layers. The draft's attention layers have their own metadata (no `g4_tree`).

## 7. Greedy acceptance, KV compaction, draft state

**Acceptance** (`accept_greedy`, `accept_greedy_batched`): target argmax `t_v` at every node row (all 1 + N rows are
logits rows already). Walk from the root: emit `t_v`; continue into the child of v whose token is `t_v`; stop when
none. Output per request: `sampled [R, NB]` = path tokens + bonus (`num_sampled = a + 1`), the path node indices,
and `num_rejected = N − a` — the shapes `post_update`, the async output copy and the scheduler already consume.
The argmax must be computed exactly as the non-speculative greedy sampler does (logits → final softcap 30 → argmax,
ties → lowest id), so a node's emitted token is the token plain decoding would emit given the same logits. GPU form:
one Triton program per request walking ≤ D levels over the gathered (parent, token) arrays (Phase 2; the torch
batched version is graph-capturable meanwhile).

**KV compaction** (`kernels/tree_kv_compact.py`): accepted path `0 = p_0 < p_1 < … < p_a`; for k ≥ 1 with
`p_k ≠ k` copy token `ctx + p_k → ctx + k` in all 48 target layers (two layer classes: 40 sliding, 8 KV heads × 256,
block 16; 8 global, 1 × 512, block 64; per-layer KV-cache group → block table). In place, k ascending, barrier
between read and write: a destination `ctx + k` can only be the source of an earlier move (`p_m = k`, m < k),
never of a later one (`p_m ≥ m > k`). One launch per layer class (pointer tables to every layer's cache and every
group's block table, as vLLM's `_compute_slot_mappings_kernel` does), fixed grid, `acc_len = 0` exits — graph-safe.
Bytes: 336 KiB per moved token per request (all layers), i.e. ≤ 4 MiB for a fully off-chain 12-token path.
Runs in `sample_tokens` after `postprocess_sampled`, before `propose` (the draft reads the committed KV).

**Next draft state** (`next_draft_state`): new root = bonus token b at position `ctx + a + 1`. The draft's root
row = (b, target hidden of query row `q0 + p_a`, position `p = ctx + a`, seq_len `p + 1`) — the chain's draft
prefill row, with `last_token_index` replaced by the accepted leaf's row. Exactly the existing
`mtp_draft_prefill_last` 1-row-per-request path with a different row index.

## 8. Draft tree expansion

The draft is a recurrent cell: row(v) = (token[v], hidden_out(row(parent v)), position p, KV [0, p]). Expanding a
node = one draft row; its children are the top-k of that row's distribution. All rows of a request share the same
position and KV; rows of a pass are independent.

* Candidates: `mtp_draft_head_q` already computes the exact BF16 logits of the top-32 (INT4 scan + rescore). It
  gains an output of the top-K (token, logit) pairs per row; log-probabilities = logit − logsumexp(top-32) (the
  truncated softmax `spec_stats` already uses; the tail only perturbs tree shape, never outputs).
* **Static shape (Phase 3a)** — `static_template(12, L)`: chain rows produce chain + rank-2 sibling for free;
  each sibling's top-1 side chain needs rows at the following passes, so pass p has 1 + min(L, p − 1) rows
  (B = L + 1: 4 rows for L = 3), 12 passes as today, 55 nodes (L = 3) / 76 (L = 6).
* **Dynamic shape (Phase 3b)** — `eagle2_tree`: pass 0 expands the root; pass p expands the B best nodes (cumulative
  log-prob) created in pass p − 1, each with its top-K children; finally the N best nodes by cumulative score are
  kept (ancestor-closed because a child never scores above its parent) and renumbered chain-first. B ≈ 4, K ≈ 4,
  12 passes. Selection = small top-k kernels on device per pass (B·K candidates), no host sync.
* Draft attention for B rows per request: with the tree verify kernel itself (T = B rows, zero ancestor bits,
  context = p + 1) the K/V tiles are read once for all B rows; otherwise B pseudo-requests sharing a block-table row
  (expanded `idx_mapping` in `gather_block_tables`) through vLLM's kernel.

## 9. CUDA graphs and batch-size gating

* Target: one FULL decode graph per (padded batch size, 1 + N) — vLLM captures them for every value in the dynamic
  SD schedule. The tree kernel's grid is a function of (R, max_nodes) only. Tree buffers are persistent, gathered in
  graph-safe kernels.
* Acceptance, compaction, position rewrite: fixed-grid kernels, launched eagerly outside the target graph (as the
  rejection sampler is today).
* Draft: one FULL graph per (R, B) for the whole multi-pass loop (like `_generate_fused_drafts`): fixed rows per
  pass, top-k selection on device.
* Gating: trees only while R · (1 + N) stays in the weight-read-bound regime and attention stays cheap. Starting
  table (to be fitted from the bench + Phase 2 serving): c = 1: N = 63 (95 at ≤ 2K context); c = 2: 63; c = 3–4:
  31–47; c ≥ 5: chain as today. Context-length gating (smaller N at 8K) is a host-side choice per step (the
  scheduler's count is per batch size only, so Phase 2 would pick the budget by batch size and cap the tree size on
  the device by context).

## 10. Greedy output equivalence

Every accepted node's logits come from attention over exactly its own prefix (committed context + its ancestors)
at the same RoPE positions sequential decoding uses, and its K/V depend only on that prefix; after compaction the
cache holds what sequential decoding would have written. The emitted tokens are the target's argmaxes along the
accepted path, so the output equals non-speculative greedy decoding up to floating-point reduction order (split-K
partition, packing, GEMM M) — the same class of near-tie effects as today's chain (D-081 gate). The bitmask/walk
logic is tested to produce the plain greedy stream exactly (`test_tree_spec_decoding_equals_greedy_decoding`), and
the serving gate (8 greedy probes, near-ties only) applies unchanged.

## 11. Unverified (Phase 1)

* Nothing ran on a GPU: Triton compile of every variant on sm_120, registers/spills (the `g_m64_n16_dv512` variant
  may spill), the `int64 → pointer` cast in the compaction kernel (same idiom as vLLM's `_load_ptr`), speed.
* vLLM's per-layer cache physical layout (NHD assumed in the benches; the kernels take strides) and that layer
  classes share strides.
* That 48 per-layer caches map to 6 KV-cache groups (5 sliding + 1 full) with block sizes 16 / 64; the compactor
  takes whatever groups the engine reports.
* LM-head/logits cost at 64–256 rows and the GEMM crossover on sm_120: measure in Phase 2 (`gemm_bench` at M = 64,
  128, 256).
* `attention_k_eq_v` on Gemma 4 global layers: K and V caches may alias; the kernels read K and V views separately
  either way.

## 12. Plan

**Phase 2 — engine integration (≈ 3–4 days authoring + 4–6 GPU iterations).** New image patches
(`tree_spec_runner` on model_runner.py, `tree_attn` on triton_attn.py, a speculator edit), env-gated
(`G4_TREE_BUDGETS` unset = upstream byte-for-byte):
1. Milestone 1, leaf siblings: chain of 12 + rank-2..k children of every chain node as leaves (no extra draft rows:
   the head's top-k at each chain row). Exercises positions, tree attention routing, acceptance, compaction, draft
   root row from the accepted leaf, dynamic-SD budgets and graphs. Measure verify cost vs N and the +3–8 % ceiling;
   greedy gate.
2. Position rewrite kernel, `g4_tree` attention metadata + routing (target layers only), tree acceptance replacing
   the rejection sampler for tree batches (exact upstream greedy argmax incl. softcap), compaction in
   `sample_tokens`, root-row draft prefill.
3. Fused LM head + softcap + argmax for tree rows if the logits buffer shows up in the profile.

**Phase 3 — draft tree expansion (≈ 2–3 days + 3–4 GPU iterations).**
1. 3a static side-chain template (B = L + 1 rows per pass, 12 passes), draft attention for B rows per request,
   draft multi-pass FULL graph per (R, B). Serving A/B vs the chain at 1K / 8K × c = 1, 2, 4.
2. 3b EAGLE-2 dynamic tree on device (per-pass top-B frontier, final top-N, chain-first renumbering kernel); tune
   B, K, N per batch size from `spec_stats`-style acceptance logs.

## 13. Phase 2 milestone 1 as implemented (leaf siblings)

Image patches (experimental image, all gated by `G4_TREE_BUDGETS`; unset = upstream byte-for-byte):
`tree_spec` (model_runner.py, also the shared runtime with verbatim copies of the Phase 1 kernels and the
acceptance kernel), `tree_attn` (triton_attn.py, after `prefill_attn_g4`), `tree_draft` (target-dependent AR
speculator, after `mtp_draft_prefill_last`), `tree_draft_graphs` (draft decode graph capture for depth D).
Configs `vllm-0.33.0-v2-lead-tree1` (k = 4, N = 48) and `-tree1-k2` (k = 2, N = 24): the lead plus trees at 1-2
requests, the lead's 12-chain at 3-4.

* Tree shape: chain 1..12, then for chain depth d the rank-2..k candidates as leaves under chain node d − 1
  (`leaf_template`). Candidates = `DraftHeadQ` stats top-8 (`enable_stats`, written inside the draft graphs keyed by
  `current_draft_step`); a missing candidate becomes an inert duplicate of the chain token.
* Step routing (host, `inputs`): tree requests = the requests with drafts (they lead the batch); a step is
  tree-routed iff one carries a tree or its draft count is a budget (so uniform 1 + N batches always match the
  tree-captured FULL graphs). Chain-drafted requests inside a tree step use chain topology.
* Attention: pure tree batches run only the tree kernel; mixed batches (tree requests + a prefill chunk) run the
  upstream path for the whole batch and then overwrite the tree requests' rows. Splits per (layer type, requests,
  nodes): power of two for ~2 × SMs, ≤ 16, trimmed on the device by `G4_TREE_MIN_SPLIT_TOKENS` (128); workspace
  preallocated at load for the largest tree batch. Capture: the shape rule "q_len − 1 is a budget".
* Sampling: vLLM's `gumbel_sample` at temperature 0 (the plain greedy argmax kernel) per logits row, then the
  acceptance walk; only for propose steps where every request is greedy without logits processing, logprobs or
  structured output (else the upstream N-chain for that step).
* After sampling: compaction (both layer classes, block tables taken from the step's attention metadata), then
  the draft's first row is moved to the accepted leaf and forced onto the 1-row draft prefill.
* Logs `g4bench tree_spec: {mean_accepted, sibling_accept_rate, accepted_hist}` every `G4_TREE_LOG_EVERY` steps.

## 14. Milestone 1.5 and Phase 3a as implemented

* Milestone 1.5: the verify kernel merges split partials in the last-arriving split (an atomic counter per row
  block, reset by the merger: no merge launch, graph-safe); split defaults 8 (global) / 4 (sliding); per-step tree
  rows go through one pinned non-blocking copy and are reused while the batch shape is unchanged (the milestone-1
  pageable copies stalled the host until the GPU drained, losing the overlap with the previous draft).
* Phase 3a (`G4_TREE_SIDE` = L): `side_template(12, L)` (= `static_template`), N = 54 (L = 3) / 45 (L = 2) at depth
  12. Draft pass 0 is the existing 1-row prefill from the accepted leaf; `side_expand` turns R requests into R × B
  rows (B = next_pow2(1 + L)) sharing each request's slot, position, seq_len and block-table row; `side_decode`
  replaces the fused decode loop for side budgets (and is what vLLM's decode graphs capture for (rows, N)): after pass
  j, row 0 continues the chain, row (j mod L) + 1 starts the side chain under the chain row's rank-2 candidate
  (the chain row's hidden state), other rows continue their side chains; `side_restore` gathers the N node tokens
  from the draft-head stats buffers ([row, pass, rank] per the template's source table). Configs
  `vllm-0.33.0-v2-lead-tree2` (L = 3) and `-tree2-l2` (L = 2).

## 15. Bigger static trees, dynamic tree (Phase 3b), draft rows through the tree kernel

* `G4_TREE_SIBS` = S: rank-2..S+1 siblings per chain node, each with a side chain of L; 1 + S·L draft rows per
  request (the padded capture size carries the remainder). Per-batch-size budgets truncate one shape breadth-first.
* `G4_TREE_DYN`: EAGLE-2-style. Pass 0 (root row) gives K candidates; each later pass expands the B best nodes of
  the previous pass into K candidates each (score = cumulative draft log-prob, lp_k = val_k − val_1 + log p1 from the
  head's exact rescored logits, minus 1e-5 per depth so a child never ties its parent); the N best candidates, sorted
  by depth with remapped parents and level-built ancestor masks, are selected inside the captured draft graph and
  written to per-request-slot topology buffers; the next verify gathers rows / positions from them on the device.
* `G4_TREE_DRAFT_ATTN`: inside multi-row draft loops, the draft's attention runs `tree_verify_attention` with
  `has_tree=False` (one tree of B nodes per request, depth −1, seq_len p + 1 + B → context [0, p], K/V read once per
  request) instead of vLLM's kernel per pseudo-request row.
