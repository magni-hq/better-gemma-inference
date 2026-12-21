# Decision log

Each entry: context → decision → consequence. Newest last. Amend, never rewrite.

**D-001 (2026-11-10) Scope: open-source reproduction, not a clone.** Backboard's engine, kernels and
4-bit draft shortlist are proprietary and unpublished. We reproduce only the *open baselines* (vLLM,
SGLang) and treat Backboard's numbers as external targets. Nothing in this repo claims to implement
Backboard's method.

**D-002 (2026-11-10) Branch.** The user explicitly asked for `agent/gemma4-repro` (not `main`). The
session tooling suggested `claude/trusting-allen-aa9i7x`; the user's explicit instruction wins. Only
`agent/gemma4-repro` is pushed.

**D-003 (2026-11-10) Vendor the InferenceX client** (`third_party/inferencex`, Apache-2.0, commit
`0b991451`, SHA256SUMS). Reason: the article names no commit; vendoring freezes our client. Our argv is a
strict superset of `fixed_seq.client_argv` (test-enforced) adding only `--seed`, `--tokenizer` (pinned
local snapshot), `--save-detailed`, `--metric-percentiles 50,90,99,99.9` – none alter the request stream.

**D-004 (2026-11-10) Range ratio 0.8 is primary; 1.0 is a sensitivity arm.** The article does not state
it. InferenceX uses `RANDOM_RANGE_RATIO=0.8`. With fixed 1024-token outputs, p99 E2EL ≥ 1023·p99 TPOT
must hold (proof in `src/g4bench/inference_checks.py`); 16/24 published pairs violate it, including
vLLM 1K/c1 (5432 ms < 5678 ms bound). So outputs varied in length ⇒ ratio < 1, consistent with 0.8.

**D-005 (2026-11-10) More replication than the article.** Article: 1 run/point (3 seeds at 8K/c4). Ours:
seeds 0,1,2 at every point, plus restart trials where variance matters. Seeds are interleaved across the
matrix (not back-to-back) to spread drift.

**D-006 (2026-11-10) Hardware: go straight to exact hardware (RTX PRO 6000) for the smoke test.** Modal
offers it at $3.03/h. Proxies are not cheaper enough to justify a separate debug pass (L40S $1.95/h, and
cannot fit the 8K/c64 point); H100/H200/B200 cost more and are not the article's hardware. The CPU mock
already exercises the harness for $0.

**D-007 (2026-11-10) Baseline configs carry no extra flags.** Article: "published recipes with default
settings". So no `--max-model-len`, `--limit-mm-per-prompt`, `--context-length` in baselines; those live in
`vllm-0.33.0-mtp4-textonly` (variant, E5d). Explicit `--dtype bfloat16` equals the default for this
checkpoint; `--revision` pins have no performance effect.

**D-008 (2026-11-10) Greedy decoding** is what the InferenceX client sends (`temperature: 0.0`). We keep it.
Acceptance length under greedy + random-token prompts is the dominant performance factor (roofline:
≥ 3.1 needed for the article's single-stream numbers), so we record it for every point.

**D-009 (2026-11-10) 5 % systematic tolerance** for "reproduced" (EXPERIMENTS criteria 3–4), pre-registered.

**D-010 (2026-11-10) Modal only through a deployed HTTPS bridge with proxy auth.** This environment's
egress cannot use Modal's gRPC control plane; we do not retry the CLI or use undocumented APIs. A human
deploys `modal_bridge/app.py` once (BOOTSTRAP.md). Bridge enforces allowlists, cost estimate vs cap,
single active GPU job, soft wall budget + hard timeout. Verified 2026-11-10: `https://<workspace>--g4repro-bridge.modal.run`
is reachable over HTTPS and returns `modal-http: invalid function call` (= not deployed yet).

**D-011 (2026-11-10) Admissibility categories.** (a) like-for-like: BF16 target, shipped-precision draft;
(b) output-preserving but InferenceX-inadmissible: e.g. lower-precision draft (the class Backboard's
4-bit shortlist falls in); (c) not comparable: lower-precision target weights/KV. Only (a) can "match/beat"
the article's baselines; Backboard's own result is in class (b) by its own description.

**D-012 (2026-11-10) No GitHub Actions for GPU work; no billing changes.** All paid compute goes through the
bridge with a pre-launch estimate logged in BUDGET.md.

**D-013 (2026-11-10) Budget is a proposal, not an authorization.** The $100 cap in BUDGET.md is proposed
only. No paid GPU job is launched until the user explicitly confirms a budget **and** the HTTPS bridge
answers `/health`. CPU-side Modal steps (selftest, prefetch) are also treated as paid and wait for approval.

**D-014 (2026-11-10) Real-prompt selection policy.** `numpy.random.default_rng(seed).permutation(n)` cycled to
`num_prompts = 10·conc` requests (InferenceX request count). With 80 coding prompts, conc ≥ 16 repeats
prompts; prefix/radix caching is off in every baseline, so repeats are recomputed. `n_unique`/`max_repeats`
are stored per run.

**D-015 (2026-11-10) SPEED-Bench coding set prepared by re-implementation + digest gate.** Instead of running
NeMo-Skills' prepare.py (needs `datasets` and ~35 GB), `speedbench.py` re-implements its two coding branches
(code_contests, livecodebench), fetches only the 10 rows needed from the same pinned revisions (every file
sha256-verified; LiveCodeBench stream-hashed), and refuses to write unless the digest equals InferenceX's
`PROMPTS_SHA256`. Result: **match** (`6f184545…`), i.e. byte-identical to InferenceX's golden-AL prompt set.
Prompt text is not committed (SPEED-Bench ships under an NVIDIA licence, sources under various licences);
provenance sidecars with all hashes are.

**D-016 (2026-11-10) Throughput splits used as a labelled inline-only subset, not truncated.** Rows needing
external resolution (HLE is gated; AdaLEval/BAMBOO need fetches) are excluded → 897/1536 (1k) and 808/1536
(8k) rows; the `mixed` category is absent. Under the Gemma tokenizer + chat template the "1k" prompts average
1210 tokens (994–3076) and "8k" 9372 (7638–12256): SPEED-Bench sized them for another tokenizer. We keep the
text unmodified (fidelity to the dataset) and report actual lengths; these arms are never compared to the
article. `speedbench-tp` matrix sets max_model_len 14336 for bounded-context variants; baselines use the
engine default context, so they are unaffected.

**D-017 (2026-11-10) Real-prompt arms use ignore_eos=True first** (fixed 1024-token outputs, matching the
throughput matrix's decode load). Post-EOS text can distort acceptance either way, so an EOS-honouring
variant (`ignore_eos: false`, point IDs suffixed `-eos`) is the planned follow-up, not a replacement.

**D-018 (2026-11-10) Within-run request statistics are diagnostics.** Per-request bootstrap CIs (TTFT, TPOT,
E2EL, ITL) and the Little's-law throughput estimator describe one run's sampling noise only; claims use
between-run CIs (n ≥ 3). Missing/inconsistent per-request logs are reported as states, never imputed.

**D-019 (2026-11-10) Approved budget: $10 total project cap, enforced server-side.** Supersedes the $100 proposal
(D-013 stays: nothing paid runs without explicit approval). The bridge now keeps a project-wide ledger in Modal Dict
`g4repro-budget`; every paid launch (GPU jobs, CPU prefetch, CPU selftest) reserves its worst case at the container's
cpu/memory/GPU *limits* × (Modal timeout + 900 s startup + 60 s scaledown) before spawning; per-job cap $2 bounds the
Modal timeout (876 s on RTX PRO 6000 at $3.92/h incl. CPU/memory limits); one open reservation at a time; $0.50
platform reserve for the bridge/ledger containers. Mutations are serialized through a single-container, one-input
`ledger_op` function plus a Dict lease lock (atomic put-if-absent); the ledger is one key re-read per op, so restarts
lose nothing; corrupt/unreachable state fails closed. Reservations are released only if the spawn itself failed;
otherwise settled from wall time since reservation once Modal confirms termination (uncapped; expired ⇒ worst case;
unknown poll errors ⇒ keep holding). `G4_BRIDGE_HARD_CAP_USD` is removed (per-job cap replaces it). The ledger is an
estimate gating this bridge only — explicitly **not** a Modal billing hard stop.

**D-020 (2026-11-10) Bug fixed before first deploy: Modal's poll timeout exception.** `FunctionCall.get(timeout=0)`
raises `modal.exception.TimeoutError`, which is not a subclass of builtins `TimeoutError` (verified on modal 1.6.3).
The previous bridge caught only the builtin, so a running job would have been marked ended, defeating the concurrency
limit. The new backend catches it explicitly and maps only Modal's specific terminal exceptions (InputCancellation,
FunctionTimeoutError, OutputExpiredError) to terminal states; anything else is "unknown" and keeps the reservation.
A definition test also caught that web functions cannot take `retries` (deploy would have failed).

**D-021 (2026-11-10) Estimates priced like the ledger.** `g4bench plan` now prices GPU jobs at GPU + CPU/memory limits
($3.92/h on RTX PRO 6000, +29 % vs GPU-only), so plans and ledger reservations agree. Under $10 the full seed-0 matrix
for both engines (~$13.9) does not fit; work is planned as single-point jobs, smoke first (NEXT.md).

**D-022 (2026-11-10) Engine comparisons are paired by seed at identical workload.** `engine_compare.py` pairs vLLM and
SGLang rows only when hardware class, dataset + prompt digest, ISL, OSL, concurrency, range ratio, chat template,
ignore_eos and num_prompts all match, and the same seed (=> identical request stream) exists on both sides. A pair
is GATED (no ratio printed) unless both point-runs are valid, both runs' correctness probes passed, and model pins
match. Ratios use the article's "advantage" convention; CIs are bootstrap-of-means and paired log-ratio t-CIs;
n < 3 is labelled descriptive. The article's implied vLLM/SGLang ratio is shown as a reference column only.

**D-023 (2026-11-10) Static flag preflight against pinned engine sources.** With $10 total, a server dying on a
mistyped flag is the cheapest avoidable loss. `flagcheck.py` extracts flag names with `ast` from vLLM v0.33.0
(`arg_utils.py`, `entrypoints/common/cli_args.py`; `SpeculativeConfig` fields for `--speculative-config` JSON) and
SGLang v0.5.23 (`arg_groups/fields/*.py` field names, `cli_name`, `aliases`), commits snapshots with per-file sha256
(`configs/engine_flags/`), and the runner refuses to start a server whose argv (incl. `--extra-server-arg`) has an
unknown flag. Result on 2026-11-10: all four real engine configs clean (344 vLLM / 562 SGLang flags known). Limits:
static existence only — it cannot catch invalid *values* or runtime incompatibilities (that is what E1 smoke is for).

**D-024 (2026-11-10) The paid worker body is CPU-rehearsed.** `_guarded`/`_run_job` moved from `modal_bridge/app.py` into
`g4bench/bridge_jobs.py` (app.py keeps only Volume reload/commit). `tests/test_bridge_rehearsal.py` drives the real
HTTP API → ledger → worker body → runner on the mock engine → poll → settle path, so job-spec/RunOptions mismatches
and deadline/wall-budget handling are exercised for free. Test-only allowlist overrides live in `BridgeConfig`;
production allowlists are unchanged.

**D-025 (2026-11-10) Record the engine's effective configuration per point.** Source reading (vLLM v0.33.0
`Gemma4Config.verify_and_update_config`): because Gemma 4 mixes head_dim 256 (sliding) and 512 (global), vLLM uses
FA4 for all layers when FA4 is available, otherwise **forces TRITON_ATTN**; the MTP proposer carries the target's
backend into draft layers. Which branch fires on sm_120 (RTX PRO 6000) is unknown until E1, and the backend
plausibly dominates the vLLM-vs-Backboard gap, so `serverlog.py` parses (verbatim format strings from the pinned
sources) the backend decision, selected attention backend, KV-cache tokens and max concurrency, CUDA-graph capture
time/memory, and SGLang's effective `server_args` (attention backend, effective speculative algorithm — e.g. NEXTN
vs FROZEN_KV_MTP — cuda_graph_max_bs, max_running_requests). Results schema v3 adds `eff_*` columns; each point
writes `effective_config.json`; reports show an "Effective engine configuration" table. Absent lines stay `None`.
No flags were changed: the article says default recipes, and both engines select backends automatically.

**D-026 (2026-11-10) Paid steps run only through a gated campaign.** `g4bench/campaign.py` +
`modal_bridge/campaign.py` execute `configs/campaigns/*.yaml` (e1-smoke, e2-pairs) strictly sequentially. Default is
plan-only; `--execute` re-checks before *every* step that `/health` is ok with the ledger reachable, that both
`/health` and `/budget` report exactly the approved limits (cap $10, per-job ≤ $2, max_active 1, ledger disclaimer
present), that no job is active and that `available_usd` covers the step; stops at the first failed gate or failed
expectation (selftest rc 0; prefetch coding digest = InferenceX; all points valid); cancels past `max_wait_s` but keeps
polling until termination is confirmed; logs every step to `results/budget_ledger.jsonl`. Verified live on
2026-11-10: against the undeployed bridge it refused at `/health` (404) before any POST — $0 spent.

**D-027 (2026-11-10) A Backboard-independent target for the open baselines.** Dividing the article's Backboard/SGLang
ratio table by its Backboard/vLLM table cancels Backboard and yields the article's implied vLLM-vs-SGLang advantage
for all 13 metrics at all 8 points (incl. mean/median metrics never published in absolute form), with ±0.005
rounding bounds per published ratio. Matches the absolute table where both exist (1K/c1 throughput 1.523 vs
186.8/122.6 = 1.524). `engine_compare` now reports it per metric plus a descriptive `consistent_with_article` flag
(our bootstrap CI overlaps the article bounds). Table: docs/analysis/article_vllm_vs_sglang.md. Finding: the
article's SGLang gap is a decode (TPOT) gap; p99 TTFT is at parity (0.97–1.06) at 8K.

**D-028 (2026-11-10) Step timeouts never outlive the wall budget.** Server-start (1800 s) and per-point client
(3600 s) timeouts exceeded the 876 s Modal timeout a $2 reservation buys, so a slow point would have been killed by
Modal before results/report were written (paid data lost). The runner now bounds each step by the remaining wall
budget (min 30 s); on the bridge that budget ends ≥ 180 s before the Modal timeout, so slow points are cut, recorded
invalid, and the run still returns its results.

**D-029 (2026-11-10) EOS-honouring real-prompt arm implemented.** `speedbench-coding-eos` (same 80 prompts, `ignore_eos:
false`, max 1024 tokens). Keys get a `+eos` suffix and point ids `-eos`, so it can never pool with the ignore-EOS
arm; validation accepts outputs in [1, OSL]. Throughput is not comparable across the two arms (different decode work);
the readout is acceptance length and TPOT. Planned only — not in the $10 campaigns (est. $5.78 seed 0, both engines,
pessimistic since outputs are assumed full length).

**D-030 (2026-11-10) Independent review of the budget path; 8 findings fixed before any deploy.** A fresh reviewer
(not anchored on my reasoning) read the ledger, API, Modal wiring and campaign against the modal 1.6.3 source. I
verified each claim in the SDK source, then fixed:
1. *High*: `FunctionTimeoutError` and `OutputExpiredError` subclass `modal.exception.TimeoutError`, so my poll mapped
   timed-out/expired jobs to "running" forever (holding $2 and blocking all launches). Now most-specific first.
2. *High*: cancelled/crashed/OOM calls return a non-success result raised as RemoteError/ExecutionError/
   InternalFailure — now terminal ("failed"); cancel uses `terminate_containers=True`; the worker no longer swallows
   BaseException (cancellation propagates).
3. *High*: bridge/ledger container spend was an unmetered $0.50 set-aside. Every request now touches the ledger; warm
   time is metered (gaps > 60 s count as one window) and committed as max(reserve, metered); the web function has
   `max_containers=1`; the campaign stops polling 30 min after a job's deadline.
4. *Med-high*: any spawn exception released the reservation although Modal may have accepted the call. Now only
   pre-RPC `ValueError` releases; anything else stays held and becomes an orphan.
5. *Med*: a failed attach left a running job without call id. Attach is retried; failures return the call id; orphans
   (reserved, no call id) settle at their full reservation once their deadline has passed.
6. *Med*: Modal's timeout starts at input start, so queueing/preemption could push real cost past the reservation,
   and non-finished outcomes settled at min(now, latest). Now workers refuse to start after
   `start_deadline = reserved_at + 900 s` (so start + timeout ≤ `deadline_unix`), arm a hard `os._exit` at
   `deadline_unix`, GPU `startup_timeout=900`, CPU `startup_timeout=600`; every non-finished outcome settles at the
   worst case.
7. *Low*: stale-lock stealing was not compare-and-swap. Each save now claims `ledger/commit/<version>` with atomic
   put-if-absent (stale claims older than the lease are recoverable).
8. *Low*: reservations could exceed `max_usd` by < 1 cent through rounding — now capped at the requested ceiling.
Not fixable in this design and documented: workers can still be invoked directly with a workspace token, bypassing the
ledger; the ledger remains an estimate that gates bridge launches only.

**D-031 (2026-11-10) Worker verified under engine-image conditions; a crash-every-job bug fixed.** Both pinned engine
images run Python 3.12 (read from their registry image configs: vLLM CUDA 13.0.2 with `TORCH_CUDA_ARCH_LIST` incl.
12.0 = sm_120; SGLang CUDA 13.0.3). Our dev venv is 3.13. Running the bridge worker body on Python 3.12 with only
engine-shipped packages (`scripts/check_worker_env.sh`) exposed that `GpuSampler(threading.Thread)` stored its event as
`self._stop`, shadowing `Thread._stop()` used by `join()` on ≤ 3.12 → `TypeError` on every point, i.e. every paid GPU
job would have failed. Fixed (`_halt`) with an AST guard test that fails on the old code. The same check confirms no
fastapi/pyarrow/httpx/modal/pydantic/pytest import on the worker path. New E1 risk recorded: Modal's host driver must
support CUDA 13 (metadata captures `driver_version`).

**D-032 (2026-11-10) First-order gap attribution in every exact-hardware report.** `gap.py`: TPOT ≈ step/AL ⇒ step =
TPOT × AL; bandwidth efficiency = roofline step ÷ measured step; AL needed to hit the article's mean TPOT (= 1000 /
its speed-per-user) at our step time, flagged if above draft_tokens + 1; or the step speed-up needed at our AL. Shown
against the same engine's article numbers and Backboard's. Purpose: decide after E1 whether optimization effort
belongs in drafting/acceptance or in kernels/scheduling. Diagnostic only; assumptions printed with every table.

**D-033 (2026-11-10) Bridge URL and approval variables aligned with the configured environment.** The cloud
environment's network secret is bound to `<workspace>--g4repro-bridge.us-east.modal.run` (regional host), not the
unregional host the client defaulted to; both return 404 today (not deployed). The client now defaults to the
regional host (`G4_BRIDGE_URL` still wins once visible after a session restart). The environment also defines
`G4_PROJECT_BUDGET_USD` and `G4_JOB_CAP_USD`: the campaign uses them to *tighten* (never relax) the limits it requires
the server to report, and the bridge accepts them as deploy-time aliases of `G4_PROJECT_CAP_USD` / `G4_PER_JOB_CAP_USD`.

**D-034 (2026-11-10) Optimization arms prepared; every config carries role + admissibility.** From the pinned sources:
vLLM v0.33.0 `SpeculativeConfig` exposes `num_speculative_tokens_per_batch_size` (depth by batch size) and
`draft_lm_head_quantization` ("fp8"/"nvfp4", MRv2 only; "the target verifies with its own head, so only the acceptance
length can change") — the closest open analogue of Backboard's 4-bit shortlist; SGLang v0.5.23 exposes
`--speculative-adaptive` and draft-model quantization. New flag-checked configs: vLLM mtp2/3/5/6 (E5b depth sweep),
mtp-bsched (E6, schedule to be re-derived from E5b), mtp4-draftfp8 (E6, class **b**); SGLang nextn3/nextn4 (E5b),
nextn-adaptive (E6). All configs now declare `role` (only the two article recipes are `baseline`) and
`admissibility` (a/b/c). Analysis compares only baselines with the article's open-engine numbers and pairs only
baselines in vLLM-vs-SGLang; variants are compared with Backboard only, labelled by class; class c never. All are on
the bridge allowlist; none is scheduled under the current $10 approval (each single-point job ≈ $0.8–1.0).

**D-035 (2026-11-10) Free `/estimate` preflight before any spend.** `campaign.run(execute=True)` now begins with a
free preflight: `/health` + `/budget` must show the approved limits, then every job step is sent to `/estimate`; the
campaign refuses unless each fits one per-job reservation, its worst case ≤ the approved per-job cap, and the largest
worst case ≤ `available_usd`. Order on a live bridge: verify → estimate → CPU selftest → prefetch → vLLM smoke →
SGLang smoke (same `smoke` matrix for both engines = comparable pair).

**D-036 (2026-11-10) `agent/gemma4-repro` retired; deploy from `main`.** The working branch was replayed with
attribution into PRs #2–#4 (all 23 commits patch-equivalent), merged, and deleted by the owner; it must never be
recreated. BOOTSTRAP.md now clones `main` (D-002 above is historical). Verified offline: a plain clone lands on `main`,
`pip install -e ".[bridge]"` succeeds, `modal_bridge/app.py` loads with cap $10 / per-job $2 / max_active 1 / GPU
timeout 876 s, and `modal workspace proxy-tokens` exists in modal 1.6.3.

**D-037 (2026-11-10) Paid runs must come back complete.** A real-HTTP rehearsal (uvicorn-served bridge API, fake Modal
backend, the exact `client.py verify` / `campaign.py e1-smoke --execute` commands) showed that `client.py fetch` copied
only manifest/metadata/results.csv/results.jsonl and the campaign fetched nothing — REPORT.md, correctness.json and
per-point server logs / effective config / raw InferenceX JSON would have stayed on the Modal volume. The bridge now
lists a run's files (`GET /runfiles/{run_id}`, path-traversal guarded), `fetch` downloads all of them (never
overwriting local files; > 20 MB skipped and reported), and the campaign fetches every finished job's run
automatically. `run-file-listing` is a required `/health` feature, so a bridge deployed before this change is refused
until redeployed. The campaign CLI also gains `--ledger` / `--fetch-dir`, so rehearsals no longer write to the real
`results/budget_ledger.jsonl`.

**D-038 (2026-11-11) Make the pinned engine images deployable without changing their Python.** The first `modal deploy`
(modal 1.6.3, Colab) failed for `run_vllm`: "unable to determine the version of Python installed in the Image".
`from_registry` without `add_python` requires `python` + `pip` on PATH. Source check of the pinned images: vLLM
v0.33.0's runtime stage installs vLLM into system Python 3.12 (deadsnakes; `python3` via update-alternatives, pip via
get-pip) and ships no bare `python`; SGLang v0.5.23 already has `python`/`pip` in its venv `/opt/sglang/bin` (first on
PATH). Fix: `g4bench.image_setup.python_setup_commands(engine)` is passed as `setup_dockerfile_commands` (inserted right
after `FROM`, before Modal's setup): if `python` is missing it is symlinked to the image's own `python3`; an existing
`python` is never touched; the step then asserts Python 3.12, `find_spec(engine)` and `python -m pip`, so a broken
interpreter fails at image build, not on a paid GPU start. `add_python` was rejected: it would put a second interpreter
first on PATH that cannot import the engine. Tests run the exact RUN line under /bin/sh with an isolated PATH.

**D-039 (2026-11-11) The HTTPS bridge is removed; paid runs launch directly from the owner's machine.** The bridge
existed only because the earlier cloud agent could reach Modal over HTTPS but not its gRPC control plane (D-010,
now superseded). The owner now runs the agent locally with Modal credentials in the untracked `.env` and asked for the
bridge to be eliminated. Replacement: `modal_app.py` (same digest-pinned images, Volumes, resource limits,
`retries=0`, `max_containers=1`, start-deadline + hard-kill guard, the D-038 image setup) run as an **ephemeral** `app.run()` per launch, so
nothing stays deployed; `spend.py` keeps the $10 / $2 caps locally — worst case reserved in
`results/budget_ledger.jsonl` before the call, the Modal timeout derived from it, wall-clock settlement afterwards —
and, new, reconciles against Modal's authoritative per-app billing (`modal billing report`, filtered to `g4repro*`)
before every launch, counting the larger figure, plus Volume storage accrual. Removed: `modal_bridge/`,
`bridge_api.py`, `budget.py` (Dict ledger), `campaign.py` and `configs/campaigns/` (HTTP campaign runner), their tests.
Run evidence now comes back as the worker's return value (all files ≤ 20 MB) instead of a fetch endpoint. Platform
reserve/metering (D-030 #3) is obsolete: there is no always-on web container. Trade-off: the per-launch billing lag
means a just-finished launch is counted at our estimate until Modal bills it; the gate takes the larger of the two.

**D-040 (2026-11-11) Budget plan: one server start per job, no separate SGLang smoke.** The E1 vLLM smoke
(`20261111T012903Z-…-d6761acd-a22c`, settled ≈ $0.34) showed the cost structure on RTX PRO 6000: ≈ 6.5¢/GPU-minute
at container limits, ≈ 3.5 min for server start + correctness probes, and an engine image pull (22 min for vLLM) that
happens on Modal's builder before any GPU container (≈ $0.06 billed to the app). With fresh servers per point the
16-point seed-0 matrix does not fit the remaining ≈ $9.5. New matrix `backboard-repro-shared` = `backboard-repro`
with `seeds: [0]` and `fresh_server_per_point: false`; each job selects 2–3 points with `--only` so it fits the 876 s
timeout of a $2 reservation. Points sharing a server are not independent restarts; all results are n = 1,
descriptive only (EXPERIMENTS criterion 2, unchanged). SGLang skips the smoke matrix and starts directly on
`1024x1,1024x4`: a broken engine fails in its first minutes either way, saving ≈ $0.5. Also fixed from the smoke
run: the per-run report compared the smoke's OSL-256 throughput with the article's OSL-1024 numbers (now excluded),
and Modal runs recorded no code SHA (now `G4_CODE_SHA`).

**D-041 (2026-11-11) Per-job cap raised from $2 to $3 (owner approval) for 8192×64.** 768 requests at 8K input need
≈ 13 min (vLLM) / ≈ 18 min (SGLang) of runtime plus ≈ 3 min of server start — more than the 876 s timeout a $2
reservation buys. Ahamed approved a $3 per-job cap; the $10 project cap is unchanged. Ran vLLM at `--max-usd 2.5`
(1335 s timeout; used 796 s, settled ≈ $0.94) and SGLang at `--max-usd 3` (1794 s; used 1109 s, ≈ $1.29). Other jobs
keep the $2 default.

**D-042 (2026-11-11) E5b depth sweep at 8192×4: a small, noisy gain at most.** Approved by the owner (≈ $1.5).
vLLM 0.33.0, seed 0, one shared-server job per depth, otherwise identical to the baseline recipe:

| draft tokens | config | output tok/s | vs baseline (MTP 4) | acceptance length | p99 TPOT ms | vs Backboard (529.6) |
|---:|---|---:|---:|---:|---:|---:|
| 3 | vllm-0.33.0-mtp3 | 424.4 | +5.4 % | 3.50 | – | 0.801 |
| 4 | vllm-0.33.0-mtp4 (baseline) | 402.6 | – | 4.06 | – | 0.760 |
| 5 | vllm-0.33.0-mtp5 | 423.9 | +5.3 % | 4.56 | 12.7 | 0.800 |
| 6 | vllm-0.33.0-mtp6 | 437.4 | +8.6 % | 4.99 | 13.2 | 0.826 |

Acceptance length rises with depth as expected (3.50 → 4.99), but throughput is non-monotonic: depth 3 and 5 both beat
the baseline depth 4 by ≈ 5 %. With n = 1 per config that pattern is best explained by ≈ 5 % run-to-run variation
(the baseline run may have been low), so the only defensible reading is "depth 6 is not worse and may help by up to
≈ 9 %". It closes at most a quarter of the gap to Backboard (76 % → 83 %); speculation depth alone does not explain
Backboard's lead. Not a claim; separating the effect from noise needs ≥ 3 runs of depth 4 and 6 (≈ $2.5).

*Amendment to D-042 (2026-11-11, after a second run of depth 4 and depth 6, approved by the owner, ≈ $0.70):*
depth 4 = 402.6 / 402.0 tok/s, depth 6 = 437.4 / 434.2 tok/s (acceptance length 4.06 / 4.03 and 4.99 / 4.98). Runs
repeat within ≈ 1 %, so the earlier "within noise" reading is withdrawn: **depth 6 is ≈ 8 % faster than the article's
depth 4 at 8192×4** (82 % of Backboard instead of 76 %). n = 2 per config — still below the n = 3 claim threshold,
and only one workload; the depth-3/5 +5 % results remain n = 1. The budget gate refused the depth-6 repeat at the
default $2 reservation (committed $8.18 + $2 > $10); it ran at `--max-usd 1.75` (647 s timeout, used ≈ 270 s).

**D-043 (2026-11-11) Chunked prefill: smoother tokens, little throughput.** Run-data analysis (ITL distributions) showed
≈ 22 % of vLLM's decode wall time at 8K/c4 is spent stalled behind 8K prompts prefilled in one ≈ 600 ms step
(`max_num_batched_tokens=8192`); 52 % at 8K/c16, 71 % at 8K/c64. `--max-num-batched-tokens 2048` is refused by
v0.33.0 for Gemma 4 ("Chunked MM input disabled but max_tokens_per_mm_item (2496) …"), so 3072 was used. Depth 6 at
8K/c4: 441.7 vs 435.8 tok/s (+1.4 %), p99 ITL 584 → 274 ms, stall share 23 → 21 %: the prefill work is the same,
only spread out. Kept in the combined candidate for its latency effect.

**D-044 (2026-11-11) Split-K attention via CUDA-graph capture sizes: the first step-speed win.** From the pinned
vLLM v0.33.0 source (two independent agent reads): Triton unified attention uses its split-K ("3D") kernel only
when `num_seqs * cdiv(q_len, BLOCK_Q) <= seq_threshold_3D` and `q_len <= 8`; the threshold is `128 // num_kv_heads`
(= 16 from Gemma 4's model-level 8 KV heads) snapped to the nearest CUDA-graph capture size (ties → smaller). Gemma
4's 8 global layers have 1 KV head and head_dim 512, so BLOCK_Q = 1 and 4 requests × (k+1) > 16 tokens fall back to
the 2D kernel (≈ 24 CTAs on ≈ 188 SMs over 8K×512 KV) — which explains the depth 3 → 4 step-time cliff. Capture
sizes `1 2 28 32 …` (all of 3..27 dropped) raise the threshold to 28 = 4 × 7. Lossless (same math, FP reduction order
only). Depth 6 at 8K/c4: **472.4 vs 435.8 tok/s (+8.4 %)**, median ITL 30.1 → 26.6 ms. Depth 7 cannot benefit at c4
(threshold 32 would require dropping size 1). Combined candidate `vllm-0.33.0-mtp6-splitk-chunk3072`: **1K/c4
765.1 tok/s (98 % of Backboard's 779.4; +18 % over the article's vLLM)**, **8K/c4 488.3 (92 % of 529.6; +23 %)**. n = 1.

**D-045 (2026-11-11) Project cap raised to $20 by the agent under the owner's open authorization.** The owner wrote
that more Modal credits beyond the $10 allowance may be used if necessary, without waste, and started an
unbounded iteration loop. An unbounded loop needs a hard stop, so `spend.Caps` is set to $20 total / $3 per job;
the environment can only tighten it. Past $20 the loop does CPU-side work only and asks for a new figure.

**D-046 (2026-11-11) Engine-image patches; the sm_120 tile patch is retired, the draft-prefill patch is kept.**
Build-time source patches live in `src/g4bench/patches/`; `modal_app.py` applies those named in `VLLM_PATCHES` to a
separate image `g4repro-vllm-patched` (the digest-pinned base stays untouched), a config selects it with
`image_patches: [...]`, and the applied list is recorded as `G4_IMAGE_PATCHES` in run metadata. vLLM v0.33.0, seed 0,
n = 1, compared with the unpatched `vllm-0.33.0-mtp6-splitk-chunk3072` runs (`…-2d15`, `…-d1cf`):
- `sm120_attn_tiles` (Triton prefill tiles for head_dim 256/512 on sm_120, sized to fit ≈ 99 KB shared memory;
  `…-110f`): 8K/c1 182.5 vs 182.3 tok/s, mean TTFT 662 vs 662 ms; 8K/c16 860.0 vs 863.1 tok/s. No measurable gain:
  prefill is GEMM-dominated, not attention-tile bound. Retired.
- `mtp_draft_prefill_last` (the Gemma 4 MTP draft runs prefill only on each request's last prefill token; lossless
  because the Gemma 4 draft is KV-shared with the target and row-wise, and the target verifies every token;
  config `vllm-0.33.0-mtp6-splitk-chunk3072-draftlast`, `…-930d`): 8K/c16 **885.3 vs 863.1 tok/s (+2.6 %)**, 8K/c1
  mean TTFT 638 vs 662 ms (−3.6 %), 183.3 vs 182.3 tok/s; acceptance length 5.09 vs 5.10 (unchanged). Kept. Descriptive (n=1).

**D-047 (2026-11-11) Depth by batch size (E6a) and the single-config candidate E6b.** `vllm-0.33.0-dyn-splitk-chunk3072`
(`…-85e7`) = the D-044 combined config with `num_speculative_tokens_per_batch_size` [[1,8,6],[9,24,5],[25,4096,4]]:
1K/c64 3674 tok/s (fixed depth 6: 3603; baseline depth 4: 3668), 8K/c4 481.0 (488.3), 8K/c16 848.3 (863.1). Depth 4
helps at c64; depth 5 hurts at c16 (acceptance length 4.63 vs 5.10). E6b therefore uses [[1,32,6],[33,4096,4]].
A throughput model (step-level replay of the chunked-prefill scheduler, calibrated on the measured runs; RMS error
0.35 %, validation max 2.4 %) attributes 31 / 55 / 69 % of wall time to prefill at 8K c4 / c16 / c64 and
predicts that ≈ 10–15 % faster prefill is the single biggest remaining lever. E6b = `vllm-0.33.0-best-e6b`: depth
schedule + split-K capture sizes + 3072-token chunks + `mtp_draft_prefill_last`. Descriptive (n=1, seed 0):

| workload | E6b tok/s | vs Backboard | previous best / baseline | run |
|---|---:|---:|---|---|
| 1024×1 | pending | pending | | |
| 1024×4 | pending | pending | | |
| 1024×16 | pending | pending | | |
| 1024×64 | 3710 | 0.971 | 3603 (D-044 combined), 3674 (E6a) | `…-d129` |
| 8192×1 | pending | pending | | |
| 8192×4 | pending | pending | | |
| 8192×16 | pending | pending | | |
| 8192×64 | 1149 | 0.916 | 1098 (D-044 combined, `…-aee1`) | `…-d129` |

**D-048 (2026-11-11) SGLang 0.5.23 slowness diagnosed from source; no GPU run yet.** SGLang's steps are ≈ 1.6× slower
than vLLM's because target-verify attention on sm_120 uses the Triton extend kernel without KV splitting (split-KV
verify is AMD-only in v0.5.23), so the 8 global layers (head_dim 512, 1 KV head) scan the 8K prefix serially — the
same problem vLLM's split-K kernel fixes (D-044). No server flag changes this. Prepared, not run:
`sglang-0.5.23-nextn-fair64` (`--max-running-requests 64`, `--cuda-graph-max-bs-decode 64`; makes c64 like-for-like
after SGLang's automatic cap of 48) and `sglang-0.5.23-nextn-fast` (+ `--triton-attention-num-kv-splits 32`, which
reaches the draft decode kernel only).

**D-049 (2026-11-11) Profiling mode for E5g.** `g4bench modal job ... --profile-key <ISLxconc>` starts vLLM v0.33.0
with `--profiler-config` (torch profiler, CPU + CUDA, gzip) and `VLLM_CUSTOM_SCOPES_FOR_PROFILING=1`, captures a short
steady-state window via `/start_profile` / `/stop_profile`, and writes `points/<id>/profile_summary.{json,md}`
(kernel classes, per-step summary). Profiled rows carry profiler overhead and are excluded from analysis and
comparisons. First run (E6b at 8192×4) pending.

**D-050 (2026-11-11) Single config E6b measured at all 8 workloads; profile says the rest is GEMM kernels.**
`vllm-0.33.0-best-e6b` (vLLM v0.33.0 + `mtp_draft_prefill_last` patch, split-K capture sizes, 3072-token chunks,
depth 6 up to 32 running requests then 4), seed 0, n = 1, output tok/s vs Backboard: 1K c1/c4/c16/c64 223.9 / 768.1 /
2106 / 3710 (1.100 / 0.986 / 1.012 / 0.971); 8K c1/c4/c16/c64 183.2 / 497.8 / 853.9 / 1149 (1.023 / 0.940 / 0.888 /
0.916). 5/8 within 5 %, geometric mean 0.977 (article vLLM recipe: 0.881). 8K/c16 is 3.5 % below the same settings
without a depth schedule (885.3, `…-930d`) — schedule cost (partial graphs) or noise; untested. Torch profile of E6b at
8K/c4 (4 s window, `…-0d48`): GPU idle 0.5 %; GEMM 74 %, attention 20 %, norm/activation 5 %, sampling and
spec-decode bookkeeping < 1 %; GEMMs are CUTLASS sm_80 mma.sync kernels from cuBLAS (decode-sized ones as 32×32 WMMA
tiles, 16 % of GPU time); decode step ≈ 19.8 ms GPU, prefill-carrying step ≈ 211 ms. sm_120 has no wgmma/tcgen05, so
no flag selects faster BF16 GEMMs. Conclusion: the remaining 8K gap (6–11 %) is GEMM kernel efficiency — custom kernel
work, outside what configuration can reach. Paid experimentation paused here (≈ $13 billed of the $20 cap).


**D-051 (2026-11-11) Kernel lab; project cap raised to $50 by the agent.** The owner's go-ahead to "use a lot more"
Modal credits was open-ended, so the agent set `spend.Caps` to $50 total / $3 per job (the environment can only
tighten it). New command `g4bench modal script --path <repo script>` runs a repo script on the RTX PRO 6000 inside the
digest-pinned vLLM image, under the same spend gate (default reservation $1.75), and copies whatever the script writes to
`$G4_OUT_DIR` into `results/kernels/<run id>/` (JSON + stdout/stderr). Each kernel bench below cost ≈ $0.08–0.12.

**D-052 (2026-11-11) BF16 GEMMs are already at the hardware limit; cuBLAS 13.10 ships as an image build step.**
`kernels/gemm_bench.py`, Gemma 4 12B linear shapes (sliding/global qkv and o, MLP gate_up/down) × per-forward counts:
- First run (`…-gemm_bench-c46eac`) reported decode linears *below* the weight-read floor (11.2 ms/forward at M=28 vs
  14.9 ms): the 128 MB L2 held the weights between repeats. Withdrawn as an artefact.
- Cold-weight rerun (`…-gemm_bench-025434`, weights rotated through > L2): decode linears 15.3 / 15.8 / 17.1 ms/forward
  at M = 4 / 28 / 112 vs the **14.9 ms weight-read floor at the measured 1.46 TB/s** copy bandwidth (94 % at M=28);
  prefill per-shape 341–427 TFLOPS at M=3072 vs ≈ 415–440 TFLOPS measured peak (peak probe 406.5 / 415.1 in the
  two runs). `torch.compile` max-autotune never won (0.51–1.01× of cuBLAS). n=1 per run.
- CuTe DSL sm_120 dense GEMM (NVIDIA/cutlass v4.8.0 `blackwell_geforce` example, 6 tile configs, `…-bench-916b9a`):
  prefill linears at M=3072 **169.4 vs 168.0 ms/forward** (0.992×); per shape 0.94–1.06× at M=3072, 0.76–1.05× at
  M=1024, 0.71–1.02× at M=28. Best-of-both 166.7 ms (−0.8 %): not worth a custom path.
- cuBLAS 13.10.0.20 vs the image's 13.1 (cublasLt 131000 vs 130101), interleaved stock/new/stock/new, n=2 each
  (`…-cublas_upgrade_bench-af4bfc`; the first run `…-7d63ed` was not interleaved): linear ms/forward 15.77 → 15.46
  (**−2.0 %**, M=28), 61.98 → 60.07 (**−3.1 %**, M=1024), 170.18 → 166.92 (**−1.9 %**, M=3072). Shipped as a build
  step of the patched image (`g4repro-vllm-patched`); lossless (same math, different kernels).
- Spec correction (research): the RTX PRO 6000 Blackwell **Server Edition** is rated **1597 GB/s**; the measured 1.46 TB/s
  copy is 91 % of that. Conclusion: there is no GEMM headroom
  left that a kernel can buy on this GPU at BF16.

**D-053 (2026-11-11) Attention: one shared split-K threshold misroutes Gemma 4's two layer types.**
`kernels/attn_bench.py` (`…-attn_bench-c6c4db`, vLLM 0.33.0 Triton unified attention, verify q_len 7, cold KV, CUDA
graphs; numerics vs reference ≤ 0.008 abs) per forward (8 global + 40 sliding layers): the threshold that suits the
1-KV-head global layers is wrong for the sliding layers and vice versa. 8K/c16: **10.2 ms with vLLM's routing vs 6.9 ms
with the best path per group** (floor 5.2 ms; global 577 → 387 µs/layer, sliding 141 → 94 µs/layer); 8K/c64 28.5 vs 26.9
ms; 1K/c16 4.87 vs 4.35 ms; c1/c4 already optimal. Packed-row (MQA-style) split-K kernels for the global layers save
only **≈ 0.5 ms/forward at 8K/c4** (2.67 → 2.16 ms): repeat reads of the single KV head are absorbed by L2. Patch
`splitk_per_group` gives each attention group its own `seq_threshold_3D` (`G4_SPLITK_T_FULL=112`,
`G4_SPLITK_T_SLIDING=8`); lossless (FP reduction order only). The packed-row kernel is not shipped.

**D-054 (2026-11-11) Draft head: the 12B assistant has no centroid shortlist; quantized scan + exact BF16 rescore.**
The downloaded `google/gemma-4-12B-it-assistant` config has `use_ordered_embeddings: false`: the head is the dense,
tied 262144 × 1024 BF16 embedding (SOURCES corrected; only the E2B/E4B assistants use ordered embeddings), i.e. 512 MB
read per draft token: 369 µs at M=4, 395 µs at M=28, i.e. **≈ 2.2 ms per depth-6 draft step** at c4. `kernels/draft_head_scan.py`
(`…-draft_head_scan-556087`, real weights, 4096 synthetic activation rows, CUDA graphs) scans a quantized copy, keeps the
top k and rescores those k exactly in BF16: at M=28, k=32, BF16 head 395 µs → **FP8 fused 212 µs (1.86×)**, **INT4
fused 137 µs (2.9×)**. Top-1 recall vs the BF16 argmax ("realistic" set, k=8/32/64): FP8 0.992 / 0.996 / 0.996, INT4
0.975 / 0.981 / 0.984 (random set: FP8 1.000). Neither meets the 0.999 bench criterion, so acceptance in serving is
the real test; a miss only lowers acceptance, never target output. Patch `mtp_draft_head_q` (`G4_DRAFT_HEAD_Q=fp8|int4`,
`G4_DRAFT_HEAD_K=32`) replaces the head + argmax; draft precision lowered → **class b** (D-011). Bug: during CUDA-graph
capture the draft sees uninitialised hidden states, all scores were NaN and the 2^30 "no candidate" sentinel became the
draft token, tripping the embedding index assert (E8a run `…-4b53`, 0/2 valid). Fix `ab3fc93`: fall back to a valid
token when all scores are NaN.

**D-055 (2026-11-11) Third-party drafters: DSpark is slower; the rest are not run.** `vllm-0.33.0-dspark-block7`
(`deepseek-ai/dspark_gemma4_12b_block7`, 3.43 B params, block 7, own non-causal KV cache, no image patch;
`…-dspark-block7-…-cc48`, seed 0, n=1, probes 8/8): **1K/c1 211.0 vs 223.9 tok/s** (E6b), **8K/c4 443.4 vs 497.8**,
acceptance length 5.06 / 4.55 — at least as long as Google's assistant on random-token prompts, but (likely) its 5 full-width
layers cost more per step than the extra acceptance saves; ≈ $0.42 billed. `vllm-0.33.0-dloopmtp-e6b` (`naver-ai/DLoop-MTP-gemma-4-12B-it`,
same architecture as Google's assistant) prepared, not run. DFlash and Eagle3 rejected without a run: the DSpark paper
(same authors) reports both below DSpark in accepted length on Gemma 4 12B (e.g. 5.45 / 5.87 vs 6.05 on GSM8K), and DSpark
already loses. Neither the DSpark nor the DLoop HF repo states a licence (no model card / licence tag); both are labelled
"third-party drafter", never a like-for-like recipe change.

**D-056 (2026-11-11) Combined config E8a beats Backboard on the geometric mean (n=1).** `vllm-0.33.0-best-e8-all` =
E6b + `splitk_per_group` (D-053) + `mtp_draft_head_q` FP8, k=32 (D-054) + cuBLAS 13.10 (D-052), patched image, class b,
seed 0, n=1, probes 8/8 on every run. Output tok/s (vs Backboard; vs E6b):

| workload | E8a tok/s | vs Backboard | vs E6b | acceptance length | run |
|---|---:|---:|---:|---:|---|
| 1024×1 | 238.1 | 1.17 | +6.3 % | 5.32 | `…-d1a0` |
| 1024×4 | 813.1 | 1.04 | +5.9 % | 5.11 | `…-d1a0` |
| 1024×16 | 2235 | 1.07 | +6.1 % | 5.15 | `…-d1a0` |
| 1024×64 | 3916 | 1.02 | +5.6 % | 4.20 | `…-400b` |
| 8192×1 | 197.5 | 1.10 | +7.8 % | 5.03 | `…-d1a0` |
| 8192×4 | 528.0 | 0.997 | +6.1 % | 5.25 | `…-0b3c` |
| 8192×16 | 945.8 | 0.983 | +10.8 % | 5.09 | `…-0b3c` |
| 8192×64 | 1170 | 0.933 | +1.8 % | 4.12 | `…-e87a` |

**Geometric mean 1.039** (E6b 0.977); 7/8 within 5 % or above, 5/8 above. Not a "beats Backboard" claim under the
pre-registered criteria (n=1, class b). 8K/c64 remains prefill-bound (D-047 model: ≈ 69 % of wall time), which no change
here touches. Spend ≈ $15.7 billed in total of the $50 cap.

**D-057 (2026-11-11) Two concurrent paid launches.** The spend gate (`spend.MAX_OPEN_LAUNCHES = 2`, `6093a88`) now
admits a second launch while one is open. Every open reservation already counts at its worst case in `committed`, so
the $50 total / $3 per-job cap is unchanged; the environment can still only tighten the limit. Used to run repeats
and the E8b/E8c variants side by side.

**D-058 (2026-11-11) Experimental patched image on its own app.** Patches under evaluation go into
`VLLM_PATCHES_EXP` = `VLLM_PATCHES` + `prefill_attn_g4`, built as a separate image on the Modal app
`g4repro-vllm-patched-exp` (`7f76c3d`). A config whose patches are a subset of `VLLM_PATCHES_EXP` but not of
`VLLM_PATCHES` is routed there. The production patched image (`g4repro-vllm-patched`) stays byte-identical, so the
E8a repeat series (D-060) runs on one image throughout.

**D-059 (2026-11-11) Packed-head prefill attention lifts 8K; 8K/c64 still just below Backboard.**
`kernels/prefill_attn.py`: FlashAttention-2-style prefill kernel that packs the (token, head) rows sharing one KV head
into one tile, so each K/V block is read once per group. Bench (`…-prefill_attn_bench-01f4bf`, 8192-token prompt in
3072/3072/2048 chunks, 8 global + 40 sliding layers, CUDA graphs): prefill attention **189.8 → 114.0 ms per prompt**
(global 12.9 → 9.2 ms per layer, **1.40×**, `m64_dv512_n32_d64`; sliding 2.17 → 1.01 ms per layer, **2.15×**, `m64_dv256_n64_d64`); max abs
difference vs vLLM ≤ 0.016, i.e. within BF16 rounding. Patch `prefill_attn_g4` (`G4_PREFILL_ATTN=1`, experimental
image, D-058) sub-batches each attention call: the decode/verify prefix (q_len ≤ 8) goes to vLLM's kernel, prefill
rows to the new kernel. Lossless (FP reduction order only); class unchanged (b, from the draft head). Serving, seed 0,
n=1, probes 8/8, acceptance unchanged:
- E8b `vllm-0.33.0-best-e8-pfa` (E8a + `prefill_attn_g4`): 8K/c4 **525.2**, 8K/c16 **986.0**, 8K/c64 **1226** tok/s
  (0.992 / 1.025 / 0.978 of Backboard; `…-0460`, `…-e5f7`).
- E8c `vllm-0.33.0-best-e8-pfa-c8k` (E8b + 8192-token prefill chunks): 8K/c64 seeds 0/1/2 **1243.4 / 1219.0 /
  1140.6** (mean 1201.0, 0.958, n=3); 8K/c4 seeds 1/2 508.0 / 535.3 (mean 521.6, 0.985, n=2); 8K/c16 seeds 1/2
  1000.0 / 975.7 (mean 987.9, 1.027, n=2).
A step-level model predicted 1.017 (E8b) / 1.045 (E8c) of Backboard at 8K/c64; measured 0.978 (n=1) / 0.958 (n=3).
The model over-predicts by 4–9 %; part of that is hardware spread (D-060).

**D-060 (2026-11-11) Repeats: 1K beats Backboard; 8K is a statistical tie, not a proven win.** E8a
(`vllm-0.33.0-best-e8-all`, production patched image) at all 8 workloads, seeds 0/1/2, n=3, 24/24 points valid.
Mean output tok/s, ratio to Backboard and Student-t 95 % CI of the ratio (t₂ = 4.303):

| workload | seeds 0 / 1 / 2 tok/s | mean | vs Backboard | 95 % CI |
|---|---|---:|---:|---|
| 1024×1 | 238.1 / 233.6 / 232.7 | 234.8 | 1.153 | 111.8–118.8 % |
| 1024×4 | 813.1 / 814.1 / 818.5 | 815.2 | 1.046 | 103.7–105.5 % |
| 1024×16 | 2235 / 2178 / 2207 | 2207 | 1.060 | 102.6–109.4 % |
| 1024×64 | 3916 / 3906 / 3929 | 3917 | 1.025 | 101.7–103.2 % |
| 8192×1 | 197.5 / 184.6 / 198.3 | 193.5 | 1.080 | 97.3–118.7 % |
| 8192×4 | 528.0 / 488.4 / 507.3 | 507.9 | 0.959 | 86.6–105.2 % |
| 8192×16 | 945.8 / 948.5 / 928.7 | 941.0 | 0.978 | 95.1–100.6 % |
| 8192×64 | 1170 / 1083.9 / 1092.6 | 1115.6 | 0.890 | 79.5–98.4 % |

Geometric mean of the means 1.021. All four 1K CIs lie above 100 % of Backboard. At 8K the best measured config per
workload has means 0.958–1.080 (E8a at c1, E8c at c4/c16/c64), with CIs spanning 100 % — and E8c at c4/c16 is n=2.
Cause of the width: Modal assigns a different physical GPU per launch (19 distinct GPU UUIDs over 20 E8 runs), and some
run hot. All three slow 8K/c64 runs are throttled: E8a seed 1 **1083.9** (mean SM clock 2220 MHz, min 2040; GPU
83 °C mean, 88 °C max), E8a seed 2 1092.6 (2217 MHz, 83 °C), E8c seed 2 **1140.6** (2199 MHz, min 1995; 83 °C, 89 °C
max) vs 2369–2386 MHz at 68–70 °C for E8a seed 0 (1170.2) and E8c seed 0 (1243.4). Machine-to-machine spread at 8K is
≈ 5–8 % (also 7.5 % at 8K/c4 without throttling: 528.0 vs 488.4), larger than the remaining 8K gap, so 8K vs Backboard is
a tie within noise. Not run: E8c at 1K, a third E8c run at 8K/c4 and 8K/c16. Spend ≈ $24.1 billed in total of the $50 cap.

**D-061 (2026-11-13) Same-GPU paired benchmarking; every image patch env-gated; cuBLAS chosen per config.**
An independent review found the Backboard comparison confounded by hardware: Modal gives each job a different GPU
(5-15 % spread at 8K, throttling at 83 °C; D-060). Fix: run the article's stock recipe (A) and a candidate (B) in ONE
container on ONE GPU, interleaved, so the GPU term cancels in B/A.
- `mtp_draft_prefill_last` is now gated by `G4_DRAFT_PREFILL_LAST=1` (unset = upstream); `images.ALWAYS_ON_PATCHES` is
  empty. Every config that lists the patch sets the gate; `config.LEGACY_ENV` drops gate values that reproduce the
  pre-gate behaviour from the config hash, so the E6b/E8 series keep their hashes (`e1c2c9a3`, `deccf806`,
  `92b787bd`, `6fd46fcb`, pinned by a test). The production patched image's build steps are unchanged.
- Experimental image (`g4repro-vllm-patched-exp`): cuBLAS 13.10 is no longer upgraded in place but installed with
  `pip --target /opt/cublas-13.10` (`G4_CUBLAS_SIDE`); a config selects it with `G4_CUBLAS: "13.10"` (server gets
  `LD_PRELOAD` of `libcublasLt.so.13` + `libcublas.so.13` and that lib dir on `LD_LIBRARY_PATH`), otherwise it gets the
  stock 13.1. `best-e8-pfa` / `best-e8-pfa-c8k` set it (they ran with the in-place 13.10 before; hash unchanged).
  `best-e8-all` ran on the production image with the in-place 13.10 and does not set it; paired on the experimental
  image it would get 13.1 (the `pair` plan warns). After each server start the runner scans `/proc/<pid>/maps` of the
  server tree for `libcublas*` (`points/*/cublas.json`, `metadata.json` -> `cublas`); a request that was not honoured
  invalidates the point. A stock config is refused on an image with in-place upgrades.
- Paired mode: `g4bench modal pair --a vllm-0.33.0-mtp4 --b <candidate> --matrix backboard-repro-shared --only K
  --repeats n --order ABBA` (plan only unless `--execute`). Per point and repeat: fresh server A, point, stop; fresh
  server B, point, stop (ABBA alternates AB/BA). One run dir per engine plus `results/pairs/<id>/paired.json` (B/A per
  metric, per-segment GPU clock/power/temperature, GPU UUID per pair, container). A config on a non-home image gets
  a distinct config hash (`runtime_image`), so stock runs on the experimental image never pool with stock-image runs.
- `analyze`: geometric-mean B/A with a paired-t 95 % CI on log ratios, and
  `candidate_vs_backboard = (B/A)_paired x (article vLLM / Backboard)` when A is the article recipe.
- Sizing ($3 per-job cap -> 1614 s of wall after headroom; model: 150 s server start + 30 s stop + requests at the
  article's vLLM speed, ×1.10): 8K×64 one pair ≈ 1.67 ks + gates → does NOT fit (needs ≈ $3.46; owner decision);
  8K×16 and 1K×64: 1 pair per job; 8K×1, 8K×4, 1K×1, 1K×4, 1K×16: 2 pairs (ABBA) per job.

**D-062 (2026-11-13) Per-job cap raised from $3 to $4 (owner approval).**
One 8K×64 same-GPU pair needs ≈ 2040 s of wall (two fresh servers, two 640-request points at ~1.1–1.3 ktok/s, the
greedy gate), ≈ $3.5 worst case, which the $3 cap refused (D-061 sizing). The owner approved $4 per job; the $50
project cap and the 2-launch concurrency limit are unchanged. `Caps.from_env` can still only tighten either cap.

**D-063 (2026-11-13) Greedy output-equivalence gate: amended criterion.**
The pre-registered gate (EXPERIMENTS.md, criterion 5) asked for identical greedy token ids against a BF16
no-speculation reference. It was never wired until now (`correctness.py`, `g4bench greedy promote|compare`;
reference `data/greedy_reference/vllm-0.33.0-nospec.json`: 8 prompts, 4 short and 4 synthetic 3K/8K-token, 256
tokens each, token ids plus top-2 logprobs). Result: the unmodified article recipe `vllm-0.33.0-mtp4` already differs
from the reference on 4/8 prompts, because the verify forward runs a different batch shape and kernel path than plain
decoding; exact equality is unattainable for any speculative config in vLLM. Amended criterion, applied identically to
the article recipe and to every candidate: (i) every first divergence is a **near-tie** (reference top-2 logprobs
within 0.25 nats at that position), and (ii) the identical-prefix fraction is not materially below the article
recipe's. Results: `mtp4` 4/8 identical, prefix 0.72; `best-e8-all` 4/8, 0.79; `best-e8-pfa-c8k` 4/8, 0.82;
`best-e8-pfa2-c8k` (inside the paired jobs) 3/8; every divergence of every config is a near-tie. This shows the
custom kernels and FP8 draft scan change outputs only where the target model is itself undecided; it is weaker than
bitwise identity and is reported as such.

**D-064 (2026-11-13) Prefill attention v2 (Gluon `mma_v2`), config `best-e8-pfa2-c8k`.**
v1 (D-059) left prefill attention at ~120 TFLOPS. v2 rewrites both kernels in Gluon for sm_120's `mma.sync`
(FA2 layout, explicit shared-memory staging) and a bench sweep chose `gl_m32_n32_w2x2` for global layers (head_dim
512, 1 KV head) and `gl_m64_n32_w4x1` for sliding layers (head_dim 256, window 1024): ≈ 190.8 / 190.9 TFLOPS; per 8K
prompt (8192-token chunk) prefill attention 191.2 ms upstream → 108.0 ms v1 → 73.1 ms v2. `gl_m64_n16_w4x2_kw8` failed
numerics and is excluded. The patch reads vLLM's paged KV cache directly, runs a per-shape startup check against an
fp32 reference and falls back to v1, then to upstream, with a log line. Config `vllm-0.33.0-best-e8-pfa2-c8k` =
`best-e8-pfa-c8k` with the v2 kernels selected (`G4_PREFILL_ATTN_GLOBAL` / `_SLIDING`).

**D-065 (2026-11-13) Same-GPU paired verdict: one frozen config vs the article recipe at all eight workloads.**
`g4bench modal pair --a vllm-0.33.0-mtp4 --b vllm-0.33.0-best-e8-pfa2-c8k` (D-061), 2 pairs per workload (1 at 8K×64,
which needs the $4 cap, D-062), ABBA, except that 8K×16 and 1K×64 each ran as two one-pair jobs (one AB, one BA). B/A output throughput: 1K×1 1.239, 1K×4 1.267,
1K×16 1.182, 1K×64 1.074, 8K×1 1.272, 8K×4 1.326, 8K×16 1.257, 8K×64 1.162; the two pairs per point agree within
0.1–0.8 %. Scaled by article-vLLM / Backboard: 1.14 / 1.05 / 1.06 / 1.02 / 1.13 / 0.99 / 1.04 / 1.00, geometric mean
1.053. Reading: ahead of Backboard at 6/8 workloads by this estimator, parity at 8K×4 and 8K×64. The estimator's error
is dominated by the single published figures, not by our measurement. Greedy gate inside the pair jobs: candidate
3/8 identical, every divergence a near-tie (D-063). Spend after this series ≈ $36 of the $50 cap.

**D-066 (2026-11-13) Project cap raised from $50 to $100 (owner approval) for TTFT work.**
An independent critic (2026-11-13) accepted the paired arithmetic but flagged one GPU per point, seed-0-only tuning
and evaluation, and worse p90 TTFT than Backboard at 5/8 points. The owner asked to push TTFT and approved $100;
per-job $4 and 2 concurrent launches unchanged. Spend after D-067 ≈ $50.

**D-067 (2026-11-13) TTFT: async scheduling costs one engine step of admission; config `best-e8-pfa2-sync`.**
Per-request data showed the TTFT gap was queueing, not prefill speed: against the article recipe on the same GPU our
median TTFT was already lower; p90 depends on prefill collisions. vLLM 0.33 with `--async-scheduling` runs two batches
in flight, so a request arriving while the engine waits on batch N enters batch N+2 (engine/core.py
`step_with_batch_queue`). Screens on one GPU each vs `best-e8-pfa2-c8k` (E9, `results/pairs/`):
`--no-async-scheduling` p90 TTFT 302 → 219 ms (1K×16) and 600 → 448 ms (1K×64) at unchanged throughput;
`--api-server-count 2` −5 to −7 % p90 TTFT, −0.5 % throughput (not adopted); `--max-num-batched-tokens 16384`
−2 % TTFT, −1 % throughput at 8K×4 (not adopted); `--max-cudagraph-capture-size 1280` no effect. An early-token-copy
patch was not written: the V2 model runner (used by our servers) already copies sampled tokens before drafting.
Config `vllm-0.33.0-best-e8-pfa2-sync` = `best-e8-pfa2-c8k` + `--no-async-scheduling`, paired vs `mtp4` at all 8
workloads (1–2 pairs each): throughput B/A 1.08–1.32 (estimate vs Backboard 0.99–1.14, geomean 1.053, same as
before); p90 TTFT 15–46 % below the article recipe and below Backboard's at 6/8 (behind at 8K×1 +3 %, 8K×4 +14 %).
Held-out seeds 1/2 at 8K×4 (previous config) gave B/A 1.320 / 1.335 vs 1.326 on seed 0; 8K×64 on a second GPU with B
first gave 1.165 vs 1.162. Remaining 8K TTFT is prefill compute (≈ 530 ms per 8K prompt) and collisions.

**D-068 (2026-11-14) 8K TTFT: tokenizer and prefill breakdown; config `best-e8-pfa2-sync-hybtok`.**
Server histograms at 8K×1 (D-067 config): TTFT 547 ms = engine prefill 518 ms + ~29 ms outside the engine; queue 0.
- Frontend (`kernels/frontend_ttft_probe.py`): arrival is stamped before tokenization; HF tokenization of a 7.4K-token
  prompt 13.5–14.1 ms, first-token detokenization 5.7 ms (client-side only); multimodal limits / text-only mode change
  nothing per request (no processor runs for text prompts). ~10 ms of the 29 stays unattributed (IPC, GIL).
- `VLLM_USE_FASTOKENS=1` (fastokens 0.3.6 in the experimental image): identical ids, 8K×1 median TTFT −16 to −28 ms,
  but output throughput −3.6 % and p99 TPOT +22 % at 8K×1, reproduced on two GPUs in both orders (cause not found;
  decode itself is not slower in isolation). Not adopted.
- Patch `hybrid_tokenizer` (`G4_HYBRID_TOKENIZER=1`): fastokens for prompt encoding only, HF `tokenizers` for every
  decode path; ids and streamed text identical to HF (`kernels/hybrid_tok_probe.py`). Same GPU vs the D-067 config:
  8K×1 p90 TTFT 561 → 545 ms, median 533 → 516, throughput +0.3 %, p99 TPOT unchanged. **Adopted.**
- Prefill profile of one 7,772-token step (profiler window now anchored on the first request, runner fix): 527 ms GPU
  = GEMMs 409 ms (cuBLAS 13.10, 399–428 TFLOPS), attention 68 ms (global 43, sliding 26; ~185–191 TFLOPS), GELU·mul
  22 ms (memory-bound), norms/RoPE/residual 20 ms, idle 4 ms; logits and drafter < 2 ms. Attention v3 (multi-stage
  cp.async) was slower; a shared K/V tile sliding variant (`v2:gl_m64_n32_w4x1_kvs`) is 1.12–1.16× in the bench (~3 ms
  per prompt) but unmeasurable in serving (config `-skvs`, not adopted). Remaining exact-math levers: a GEMM epilogue
  fusing GELU·mul (≤ 22 ms) or a > 250 TFLOPS global-attention kernel (~12 ms); neither attempted.

**D-069 (2026-11-14) TTFT vs TPOT at 8K×4: keep full 8K prefill steps; project cap $120.**
8K×4 p99 TPOT (ours 11.3 vs Backboard 10.3) is set by the same few requests in every run, ours and the article
recipe's: those that sit through other requests' whole-prompt prefill steps (~530 ms each, one decode step per
prefill). Median TPOT is 6.15 vs 8.5 ms for the article recipe. `--long-prefill-token-threshold` caps a chunk only
when more than one request is eligible (vLLM scheduler.py), so c=1 is untouched. Rule fixed before the result: adopt
the threshold with the lowest 8K×4 p99 TPOT if 8K×4 p90 TTFT stays under Backboard's 724 ms and 8K×64 throughput
drops < 0.5 %. Same GPU vs `-hybtok`: 4096: 8K×4 p99 TPOT −3 %, 8K×16 slightly worse, 8K×64 flat (noise level);
2048: 8K×4 p99 TPOT 11.5–11.7 → 10.4–10.8 ms, p99 E2EL → 10.7–11.0 s, but p90 TTFT 969–1126 ms (all four burst
prompts prefill in parallel at 2048 tokens per step) and median TTFT +45–55 ms. Neither meets the rule: **rejected**.
At 8K×4 these scheduler options trade one metric against the other; the frozen config takes the TTFT side (p90 TTFT
610–677 ms over 4 pairs on 2 GPUs). The owner left a further spend increase to the agent; the cap is $120 for the
confirmation pairs (spend ≈ $85 after D-069).

**D-070 (2026-11-14) Repository cleanup: raw dumps out of the tree, workspace name redacted.** The tracked tree held
456 MB of results, 394 MB of it per-request InferenceX dumps (`inferencex_result.json`, 241 files) that no analysis
reads (`analyze`, `report`, `claims` and the greedy gate use `results.jsonl`, `manifest.json`, `metadata.json`,
`correctness.json`). Those dumps, two profiler traces and the tokenizer-probe id/prompt dumps are removed from the
tree and ignored from now on; they remain in history (first parent of the PR #25 merge). Server and client logs stay (≈ 19 MB; the logs are
the evidence for active kernels and patches). The Modal workspace name in D-010/D-033 is replaced by `<workspace>`.
On the owner's instruction the history was then rewritten (D-071), which also removed the name from older commits. No secrets,
tokens, personal paths or e-mail addresses were found in tracked files; Modal resource ids (`vo-…`, `ap-…`) in run
metadata are ephemeral and kept.

**D-071 (2026-11-14) History rewrite on the owner's instruction.** The owner asked that agent-instruction files and
budget talk never appear in the published repository, including its history. Every commit was rewritten with
git-filter-repo: `CLAUDE.md`, `BUDGET.md`, the old handoff docs `STATUS.md` / `NEXT.md` and the launch ledger
`results/budget_ledger.jsonl` are removed from all commits (the ledger stays local and untracked), budget and spend
passages are removed from every version of the README files, and the Modal workspace name is redacted everywhere.
Merged topic branches were deleted. Commit SHAs before this point changed; a full bundle of the old history is kept
off-repo by the owner.

**D-072 (2026-11-15) Held-out concurrencies: the final config generalizes.** Asked whether the config only works at
the tuned batch sizes, we ran same-GPU pairs (article recipe A vs final config B, n = 2 pairs each) at concurrencies
never used for tuning: 8, 32 (the speculation-depth switch) and 48 (above it), at 1K and 8K input
(`configs/matrix/untuned-conc.yaml`). Throughput B/A: 1K × 8 1.18, 1K × 32 1.13, 1K × 48 1.07, 8K × 8 1.28,
8K × 32 1.16, 8K × 48 1.16; the two pairs at each point agree within 0.4%, and every value lies on the curve through
the tuned neighbours (1K: 1.26 @4, 1.19 @16, 1.07 @64; 8K: 1.33 @4, 1.26 @16, 1.16 @64). p99 TPOT is lower at every
pair; median TTFT is 0.49–0.84× the recipe's; p90 TTFT is lower in 11 of 12 pairs (one 1K × 32 pair 1.08×, a
first-burst outlier; its twin 0.75×). Above 32 running requests the config drafts 4 tokens like the recipe
(acceptance ratio ≈ 1.00 vs 1.25 below), so 1K × 48 gets the patches' gain but not deeper speculation; whether 6
drafts pay up to 48 at 1K is untested. The pair launcher's cost estimate now interpolates the article's throughput
between published concurrencies instead of assuming 50 tok/s for unpublished ones.

**D-073 (2026-11-18) New campaign, new repository: beat Backboard's revised numbers.** Backboard published
[Gemma 4 Revisited](https://backboard.io/blog/gemma-4-revisited) (2026-11-18): same setup, new engine version, only
output throughput and p90 TTFT published, transcribed to `configs/targets/backboard-2026-11-18.json`
(`paths.TARGETS_V2`). The work continues in `better-gemma-inference`, cloned from `gemma4-inference` with full
history so every v1 run and decision stays traceable. Two findings from the transcription:

- The 2026-11-09 article was re-read on 2026-11-18 and is unchanged (same numbers, same text). The new post's
  "previous" throughput matches it exactly, but its "previous" p90 TTFT differs at every point (1K × 16 273.6 vs
  244.6 ms, 1K × 64 509.3 vs 547.3, 8K × 4 818.6 vs 724.1, 8K × 64 3365.6 vs 3102). Both columns are kept.
- v1 against the 2026-11-09 numbers (final config, same-GPU pairs normalized through the article's vLLM figure):
  throughput ahead at 6 of 8 workloads (1.02–1.14×) and tied at 8K × 4 (0.996, 95 % CI 0.973–1.020) and 8K × 64
  (1.00); p90 TTFT ahead at 7 of 8, behind at 8K × 1 (552 vs 548.6 ms). Against the restated TTFT column v1 is also
  behind at 1K × 64 (510 vs 509.3 ms).

Gap from v1 to the new targets (factor v1 must improve by):

| workload | tok/s target | v1 | needed | p90 TTFT target ms | v1 | needed |
|---|---:|---:|---:|---:|---:|---:|
| 1K × 1  | 314.1  | 231  | 1.36× | 70.6   | 81   | 1.15× |
| 1K × 4  | 968.7  | 816  | 1.19× | 80.4   | 152  | 1.89× |
| 1K × 16 | 2636.7 | 2214 | 1.19× | 169.3  | 218  | 1.29× |
| 1K × 64 | 4246.7 | 3901 | 1.09× | 367.5  | 510  | 1.39× |
| 8K × 1  | 264.4  | 203  | 1.30× | 501.7  | 552  | 1.10× |
| 8K × 4  | 616.0  | 528  | 1.17× | 565.8  | 656  | 1.16× |
| 8K × 16 | 1138.5 | 999  | 1.14× | 1040.0 | 1327 | 1.28× |
| 8K × 64 | 1333.8 | 1256 | 1.06× | 2040.3 | 3005 | 1.47× |

Working hypotheses, in order of expected payoff (each to be tested, not assumed):

1. **Much deeper speculation at low concurrency.** v1 acceptance length is ≈ 5.0 of 7 at depth 6 with near-flat
   verify cost at c ≤ 4 (the target forward is weight-read bound). Backboard's 1K × 1 (314 tok/s ≈ 5+ tokens per
   ≈ 17 ms step) implies depth ≈ 10–12 with a cheap draft. Levers: depth 8–12 per batch size, INT4 draft-head scan
   (already in `mtp_draft_head_q`), CUDA-graphed multi-step drafting.
2. **First-burst TTFT.** 1K × 4 p90 TTFT 152 ms vs 80.4 means simultaneous arrivals are not prefilled together in
   one step (4 × 1K tokens is ≈ 25 ms of compute). Trace admission and step timing for the burst; fix scheduling,
   then make prefill and draft prefill one graph launch where possible.
3. **Prefill under load (8K × 16/64 TTFT, 1.28–1.47×).** Prefill priority / chunk placement so new prompts are not
   queued behind decode steps; faster global-layer prefill attention.
4. **High-concurrency throughput (1.06–1.09×).** Depth 6 above 32 requests (untested, D-072), fused draft loop.

Rules unchanged from v1: same model and precision (BF16 target, outputs checked against the no-speculation reference),
same-GPU A/B pairs against the article recipe, tune on seed 0, confirm on seeds 1 and 2.

**D-074 (2026-11-18) Campaign limit raised for v2.** The owner approved raising the project limit for the v2 campaign
(`spend.Caps`, D-073); the per-job limit is unchanged. Screens stay single-workload same-GPU pairs; a full 8-workload
confirmation is run only for a candidate that wins its screens.

**D-075 (2026-11-18) Depth 10 at c ≤ 4 is slower: the draft loop, not acceptance, limits low-concurrency speed.**
Same-GPU pair (`…-pair-vllm-0.33-vs-vllm-0.33-d40e`, 1K × 1, seed 0, n = 2, ABBA): `vllm-0.33.0-v2-d10` / v1 final =
**0.966 and 0.965** output tok/s (236.9 vs 245.4). Acceptance length rises 5.44 → 6.42 (+18 %), but the step grows
21.8 → 26.7 ms (mean TPOT × acceptance length), i.e. ≈ 1.2 ms per extra draft token, while the target forward is
≈ 16.4 ms (weight read at 1.46 TB/s) and the FP8 draft head ≈ 0.2 ms. Most of each draft step is therefore neither the
head nor the target. Backboard's 314 tok/s at 1K × 1 needs ≈ 5.4–6.4 tokens per ≈ 17–20 ms step, i.e. a draft step
well under 0.5 ms. Next: torch profile of the v1 config at 1K × 1 to split a draft step into layers, attention,
head, sampling and launch gaps; depth stays 6 until the draft step is cheaper. Greedy gate: both configs 8/8 probes,
only near-tie divergences (≤ 0.25 nats), as in v1.

**D-076 (2026-11-18) Per-job limit raised.** The owner left the per-job limit to the agent; it is now twice the v1
value so one container can hold three-config screens or n = 3 pairs at 8K × 64 without splitting jobs. The
project limit (D-074) is unchanged.

**D-077 (2026-11-18) Profile at 1K × 1: no launch gaps; the draft pass costs ≈ 0.8 ms, the target ≈ 17 ms.** Torch
profile of the v1 config (`…-hybtok-…-2103`, 3 s window, 138 engine steps, profiler overhead included): GPU idle
fraction **1.3 %**, so CUDA-graph/launch work cannot buy anything at c = 1. Per step (21.9 ms): target forward
≈ 17.0 ms (`execute_context` GPU time; weight-read floor ≈ 16.4 ms incl. the 1.36 ms 262144 × 3840 BF16 LM head),
leaving ≈ 4.9 ms for 6 draft passes ≈ **0.82 ms per draft token**: ≈ 0.37 ms draft GEMMs (≈ 300 MB of draft layer
weights, floor ≈ 0.21 ms), 0.18 ms FP8 head scan (`_g4_dhq_fp8_scan`), ≈ 0.27 ms attention, norms, top-k and
small kernels. vLLM 0.33.0 no longer supports online FP8 (`Fp8Config` raises for unserialized checkpoints), so
FP8 draft layers need a patch or a pre-quantized draft checkpoint (`kernels/spec_quant_probe.py`).

Arithmetic for Backboard's 314 tok/s at 1K × 1: with a ≈ 0.3 ms draft pass, depth 6 gives ≈ 5.44 / 18.8 ms ≈ 290 tok/s
and depth 8 (acceptance ≈ 6) ≈ 300 tok/s. Reaching 314 likely also needs a cheaper target step; the only large
non-floor item left is the 1.36 ms target LM head, which an exact bounded quantized scan (rescore every token whose
upper bound beats the best lower bound) could cut without changing outputs. Screens now: INT4 draft head
(`vllm-0.33.0-v2-int4`) and depth 7 at c ≤ 4 (`vllm-0.33.0-v2-d7`, verify q_len 8 keeps the 8-row GEMM tile; depth 10
needed 16-row tiles).

**D-078 (2026-11-18) INT4 draft head + depth 7: 1.060× v1 at 1K × 1; depth 8 falls off a cliff.** Same-GPU pairs at
1K × 1 (seed 0, n = 2 each, every pair within 0.3 % of its twin; greedy gate as v1: 8/8 probes, near-ties only):

| config (vs v1 final) | B/A tok/s | acceptance length | step ms (TPOT × AL) |
|---|---:|---:|---:|
| `v2-int4` (INT4 head scan, depth 6) | 1.021 / 1.022 | 5.44 (= v1) | 21.4 |
| `v2-d7` (FP8 head, depth 7 at c ≤ 4) | 1.036 / 1.035 | 5.81 | 22.4 |
| `v2-int4-d7` | **1.060 / 1.060** | 5.81 | 21.9 |
| `v2-int4-d8` | 0.959 / 0.962 | 5.93 | 24.8 |

INT4 loses no acceptance at all on these prompts (the exact BF16 rescore of the top 32 recovers every FP8 hit).
Depth 8 adds ≈ 2.9 ms per step for one draft token, far more than a draft pass. The GEMM bench rules out the linears
(15.50 ms at M = 7 vs 15.57 ms at M = 14 per forward, `…-gemm_bench-025434`). Suspect: verify q_len 9 exceeds
vLLM's `MAX_3D_QUERY_LEN = 8`, so every attention layer leaves the 3D split-K path for the 2D kernel (few CTAs at
c = 1); depth 10 (D-075) paid the same. Checking the source next; if the limit is only a heuristic, raising it to 16
would make depth 8–10 pay (depth 10 acceptance 6.42).

**D-079 (2026-11-18) `max3d_qlen`: vLLM's split-K query limit is a heuristic; patch it to an env switch.** vLLM v0.33.0
`v1/attention/ops/triton_unified_attention.py:37` `MAX_3D_QUERY_LEN = 8` ("longest per-request query run by
split-K") gates the 3D path (1070-1091); 2D and 3D are one kernel with different grids, and the only hard limit is
split-K scratch rows, which the backend sizes from the same constant (`backends/triton_attn.py` 175-180) and
`unified_attention` re-checks (3D → 2D if too few rows). Patch `max3d_qlen` reads `G4_MAX_3D_QLEN` at import
(unset = 8). `prefill_attn_g4` gains `G4_PREFILL_ATTN_MIN_Q` (runtime routing threshold, default 8) so depth-8+
verify rows stay on unified attention. Configs `v2-int4-d8-m16` / `v2-int4-d10-m16` set both to 16. Read from
GitHub after two Modal source-dump jobs were aborted by queue delay.

**D-080 (2026-11-18) 1K × 4: INT4 + depth 7 is +2.4 %; p90 TTFT is set by collisions, not the first burst.**
Pair (`…-221740Z`, n = 2): B/A 1.013 / 1.034 (≈ 836–846 vs 818–825 tok/s). Per-request TTFTs (40 requests, both
configs alike): first burst one request ≈ 73–84 ms and three ≈ 267–270 ms; steady-state arrivals (one request joining
three decoding ones) 85–101 ms; occasionally two arrivals land in the same step and both take ≈ 128–152 ms. InferenceX
p90 of 40 values is ≈ the 5th-largest, i.e. the second-worst steady-state request: **98 ms in a run without a
collision, ≈ 150 ms with one** (v1: 98 and 149 in the two A segments). v1's published 152 ms was the unlucky case.
Backboard's 80.4 ms therefore implies steady-state TTFT ≲ 80 ms and no slow collisions; ours is ≈ 95 ms against
≈ 70 ms at c = 1, so ≈ 25 ms comes from joining a running batch (waiting for the in-flight ≈ 22 ms step, plus the
verify rows and draft work in the prefill step). Levers to test: shorter in-flight steps when a request is waiting,
and a cheaper prefill step (prefill GEMMs at M = 1024 already run at ≈ 87 % of the measured BF16 peak).

**D-081 (2026-11-18) Depth 10 with split-K up to q_len 16: 1.145× v1 at 1K × 1; the 3D path is exact at q_len 11.**
Pair `v2-int4-d10-m16` vs v1 (`…-222100Z`, 1K × 1, n = 2): **B/A 1.146 / 1.144** (281 vs 245 tok/s), acceptance length
6.87, step ≈ 23.9 ms. Greedy gate: 8/8 probes; 6 divergent of 8, 5 near-ties (≤ 0.25 nats) and one at 0.375 nats
(ctx3k-b, token 206) — above the v1 near-tie threshold, so the config is not adopted on this gate alone. Kernel check
(`attn_bench --q-len 11 --max3d 16`, `…-attn_bench-eeac51`, real Gemma 4 layer shapes, paged cache): 3D path verified
(scratch written), max |err| vs fp32 reference 0.0039 (global) / 0.0039 (sliding) vs 2D 0.0042 / 0.0042, i.e. as
exact as the path upstream uses. Per call at q_len 11, 3D vs 2D µs: global 1K c1 17 / 79, c4 35 / 79, 8K c1 54 / 591,
c4 148 / 590; sliding 1K c1 18 / 60, 8K c1 22 / 60 — ≈ 2.2 ms per forward at 1K × 1 (the D-078 cliff) and ≈ 6 ms at
8K × 1. The 0.375-nat flip is a reduction-order effect at a close call, consistent with the acceptance change
(6.42 → 6.87: different but equally valid trajectories). To adopt: a wider greedy gate (more prompts) must show only
close calls, and the gain must hold at 8K × 1 and c = 4.

**D-082 (2026-11-18) Depth 10–12 with split-K 16 holds at 8K × 1; depth 12 passes the near-tie gate.** Same-GPU pairs
vs v1 (seed 0, n = 2 each, twins within 0.3 %):

| config | workload | B/A tok/s | acceptance | greedy gate (8 prompts) |
|---|---|---:|---:|---|
| `v2-int4-d8-m16`  | 1K × 1 | 1.062 / 1.059 | 6.08 | 4 near-ties |
| `v2-int4-d10-m16` | 1K × 1 | 1.146 / 1.144 | 6.87 | 5 near-ties + one 0.375 nats |
| `v2-int4-d10-m16` | 8K × 1 | 1.156 / 1.156 | 6.45 | (same server config, same gate) |
| `v2-int4-d12-m16` | 1K × 1 | **1.153 / 1.153** | 7.21 | 5 near-ties, none above 0.25 |

8K × 1 p90 TTFT unchanged (≈ 546 vs 546 ms; prefill does not depend on depth). Depth 12 is now the lead for c ≤ 4: it
passes the v1 gate unchanged, which also supports D-081's reading of depth 10's flip as a reduction-order close call.
Article-normalized (v1 × B/A): 1K × 1 ≈ 266, 8K × 1 ≈ 235 tok/s (Backboard 314.1 / 264.4). Next: depth 12 at c = 4.

**D-083 (2026-11-18) Depth 12 at c = 4: +13 % at 1K, +4 % at 8K.** Pairs vs v1 (n = 2): 1K × 4 **1.139 / 1.130**
(932 tok/s, acceptance 6.92); 8K × 4 1.054 / 1.025 (565 tok/s, acceptance 6.78). Gates clean (near-ties only).
At 8K × 4 the 52-row verify reads 4 × 8K of KV per layer and each extra draft pass competes with heavier steps, so
deep speculation pays less; a shallower depth for long contexts would need ISL-aware depth (not in vLLM's
per-batch-size schedule). p90 TTFT 109 ms at 1K × 4 (collision-dominated, D-080) and 693 ms at 8K × 4.
Article-normalized estimates (v1 × B/A) vs Backboard 2026-11-18: 1K × 1 266 / 314, 1K × 4 925 / 969, 8K × 1 235 / 264
(depth 10), 8K × 4 549 / 616. Next: deeper speculation at c = 16 (depth 8 needs `G4_SPLITK_T_FULL` ≥ 144 so the
global layers stay on split-K at 16 × 9 rows).

**D-084 (2026-11-18) Goal for v2 and what p90 TTFT actually measures.** Owner's goal: faster than Backboard on most of
the 16 published numbers, parity (within noise) on the rest. Per-request TTFTs show that at every concurrency c the
first burst of c simultaneous requests is excluded from InferenceX's p90 (10 requests per unit of concurrency, so the
burst is exactly the top 10 %): at 1K × 16 one burst request returns in ≈ 80 ms and the other 15 in ≈ 595 / 955 ms
(two prefill waves of 8 192 tokens), and p90 lands on ≈ the second-worst *steady-state* request (220–280 ms;
typical steady-state 170–180 ms; Backboard 169.3). Requests stay in waves because outputs are fixed at 1024 tokens,
so steady-state arrivals come two or more per step and their prefills share a step. Parity at c ≥ 4 therefore means
making a step that contains one or two new prefills plus c − 1 decodes shorter; the first burst does not matter.
Server-side (1K × 16, incl. warm-up requests): mean queue 32 ms, mean prefill 186 ms. `v2-c16d8` at 1K × 16: B/A
1.056 / 1.053, gate clean. `v2-c64d6` (6 drafts above 32 requests) screens next.

**D-085 (2026-11-18) 8K × 16: depth 8 adds only 1 %; 8K TTFT parity is a prefill-speed problem.** Pair `v2-c16d8` vs v1
(`…-235419Z`, n = 2): B/A 1.010 / 1.013, gate clean. Per-request TTFTs (both configs alike): the first burst again
fills the top 15 of 160; a lone steady-state arrival takes ≈ 580 ms (one 8K prefill step plus c − 1 decodes), two
arrivals in the same step put the second at ≈ 1 100–1 700 ms, and p90 is the second-worst of those (1 184 / 1 532 ms;
v1 1 273 / 1 501). Backboard's 1 040 ms ≈ 2 × their ≈ 500 ms 8K prefill (8K × 1: 501.7), so 8K TTFT parity at
c = 1/4/16 needs our prefill step ≈ 8–10 % shorter. From D-068 the 8K prefill is 527 ms GPU (GEMMs 409 ms at the
measured BF16 peak, attention 68, GELU·mul 22 at the memory floor, norms/RoPE 20) plus ≈ 19–29 ms outside the engine.
Exact levers left: a faster global prefill-attention kernel (≈ 12 ms), host/IPC overhead (≈ 10 ms unattributed),
fusing GELU·mul or norms into neighbouring kernels (≤ 22 / ≤ 20 ms, needs a custom GEMM at cuBLAS speed). At 8K × 64
prefill occupies ≈ 70 % of GPU time (64 × ≈ 550 ms per ≈ 49 s request lifetime at Backboard's rate), so TTFT there is
prefill queueing and falls steeply with any prefill or decode speed-up; scheduling (larger prefill budget,
prefill-first ordering) is the other lever and needs an 8K × 64 screen.

**D-086 (2026-11-19) Depth 6 above 32 requests loses; lead config; 1K × 64 TTFT anatomy.** Pair `v2-c64d6` vs v1 at
1K × 64 (n = 2): B/A 0.992 / 0.992 and p90 TTFT 519 / 612 vs 447 / 431 ms. Rejected: depth stays 4 above 32.
On this GPU v1's own 1K × 64 p90 TTFT is 431–447 ms (published v1 figure 510), so the gap to Backboard's 367.5 is ≈ 1.2×.
Steady-state arrivals: median 209 ms, tail ≈ 430 ms = groups of several 1K prompts prefilled in one step; the first
burst (64 requests, up to ≈ 3.96 s) is again the excluded top 10 %. `vllm-0.33.0-v2-lead` = `v2-c16d8` (INT4 head,
depth 12 / 8 / 4 at ≤ 4 / 5–32 / > 32 requests, `max3d_qlen` 16, global split-K threshold 160) is the reference for
the TTFT screens. First screen: `v2-lead-b4k` (step budget 4096 instead of 8192) at 1K × 64, so prompt groups are
prefilled over several steps and the earlier ones in a group return sooner.

**D-087 (2026-11-19) Step budget 4096 at 1K × 64: −8 % p90 TTFT within noise; FP8 draft patch needs a fresh compile.**
Pair `v2-lead-b4k` vs `v2-lead` (1K × 64, n = 2): B/A 0.999 / 0.998; p90 TTFT 450 / 431 vs 497 / 479 ms; steady-state
median unchanged (210–212 ms). The reference's own p90 differs by 10 % from v1's on another GPU (431 / 447, D-086) with
identical behaviour at 64 requests, so an 8 % TTFT effect needs ≥ 4 pairs to separate from noise. A 4096 budget also
splits every 8K prompt over two steps; not adopted. Patch `mtp_draft_fp8` (subagent, `a229256`): loads and converts
all 18 draft linears with the CUTLASS FP8 backend (294.5 → 147.6 MiB), but the engine then failed in profile_run:
vLLM's AOT compile cache on the shared Volume (`/cache/vllm/torch_compile_cache`) replayed a draft graph traced with the
BF16 weights (`assert_size_stride(... (1024, 7680) ...)`); the cache key does not include the patch. Config
`v2-lead-dfp8` now sets `VLLM_DISABLE_COMPILE_CACHE=1`; rerunning.

**D-088 (2026-11-19) FP8 draft linears with FP8 activations: 0.991×, not adopted.** Pair `v2-lead-dfp8` vs `v2-lead`
(1K × 1, n = 2, compile cache off for B): B/A 0.990 / 0.991; acceptance 7.198 vs 7.208 (the draft's FP8 math loses
nothing); step 25.2 vs 24.9 ms. Gate clean. The 18 extra per-token activation-quant launches per draft pass and
CUTLASS FP8 at M = 1 cost more than the halved weight read saves. Next form: weight-only FP8 (W8A16) — a Triton GEMV/
small-M kernel that loads FP8 weights and converts in registers, no activation quant, one launch per linear like BF16;
ideal saving ≈ 0.15 ms per draft pass (≈ 1.8 ms per depth-12 step, ≈ +7 % at 1K × 1).

**D-089 (2026-11-19) W8A16 draft linears: +2.7 % at 1K × 1; hybrid fallback above 32 rows.** Kernel bench
(`kernels/w8a16_gemv_bench.py`, `…-w8a16_gemv_bench-3066d0`, 18 draft linears, cold L2): per draft pass cuBLAS BF16 vs
W8A16 µs — M 1: 268 / 166 (best swept tile 150); M 4–16: ≈ 261 / 178–187; M 32: 264 / 230; **M 64: 266 / 329**
(loses). Deterministic, max rel err ≈ 0.002 vs the fp32 dequant reference (CUTLASS FP8×FP8: ≈ 0.025). Hot-L2 savings are
far smaller (M 1: 129 / 106). Serving pair `v2-lead-dw8` vs `v2-lead` (1K × 1, n = 2): **B/A 1.028 / 1.027** (291 vs 283
tok/s), acceptance 7.232 vs 7.208, gate clean; adopted for ≤ 32 draft rows. Because W8A16 loses at 64 rows,
`G4_DRAFT_W8A16_MAX_M` keeps a BF16 copy (+ 295 MiB) and the new opaque op `g4w8a16::linear_hybrid` runs cuBLAS above
that many rows (decided inside the op, so torch.compile does not branch on batch size and each captured graph keeps
its kernel). Config `v2-lead-dw8h` (max 32). Article-normalized 1K × 1 now ≈ 231 × 1.153 × 1.027 ≈ 274 (Backboard 314.1).

**D-090 (2026-11-19) `v2-lead-dw8h` is the new lead: +4.0 % at 1K × 4, neutral at 1K × 64.** Pairs vs `v2-lead`
(n = 2, gates clean): 1K × 4 **1.046 / 1.033** (977 / 964 tok/s, acceptance 6.98 / 6.92); 1K × 64 1.001 / 1.013 (the
> 32-row cuBLAS fallback works; acceptance 4.21 = lead). Article-normalized estimates vs Backboard 2026-11-18
(v1 × product of same-GPU ratios): 1K × 1 ≈ 274 / 314.1, 1K × 4 ≈ 962 / 968.7, 1K × 16 ≈ 2 334 / 2 636.7 (dw8h untested),
1K × 64 ≈ 3 910 / 4 246.7, 8K × 1 ≈ 235 / 264.4 (depth 10; dw8h untested), 8K × 4 ≈ 549 / 616.0, 8K × 16 ≈ 1 010 /
1 138.5, 8K × 64 ≈ 1 256 / 1 333.8. Screens next: dw8h at 8K × 1 and 8K × 4.

**D-091 (2026-11-19) dw8h at 8K: +3.7 % at 8K × 1, +2.6 % at 8K × 4; 8K × 4 p90 TTFT is a collision count.** Pairs vs
`v2-lead` (n = 2, gates clean): 8K × 1 1.037 / 1.037 (230 vs 222 tok/s; at 8K depth 12 accepts 6.64 vs depth 10's
6.45 but each pass costs more, so dw8h at 8K × 1 only matches `v2-int4-d10-m16`, ≈ 230 tok/s); 8K × 4 1.012 / 1.039
(583–590 vs 568–576). 8K × 4 TTFT: steady-state median 545 ms for both configs, but p90 (≈ 5th-largest of 40, after
three first-burst values of 1.06–2.05 s) is set by how many steady-state collisions (two 8K arrivals in one step, the
second ≈ 1.03 s) a run happens to contain: 0 → ≈ 600 ms, 1 → ≈ 680 ms (`v2-lead`: 679 / 681), 2 → 1 027 / 1 096 ms
(dw8h). Backboard's 565.8 ms implies a collision-free run. The article averages 8K × 4 over seeds 0, 1, 2 for every
engine; the final confirmation will do the same, and TTFT verdicts need ≥ 3 runs per point.

**D-092 (2026-11-19) Profiles at 1K × 16 / 1K × 64: high concurrency sits on the BF16 floors.** Torch profiles of
`v2-lead-dw8h` (3 s windows, profiler overhead included):
- 1K × 16 (78 steps, 31.0 ms mean GPU per step; decode-only 25.2 ms): GEMMs 63 %, **attention 24 %** (114 µs mean per
  call; the sliding layers read each request's whole 1K window of KV, 16 × 8 MB ≈ 134 MB per layer ≈ 92 µs at
  1.46 TB/s, i.e. at the floor), W8A16 draft linears 3.5 %, INT4 head scan 2.4 %. The draft's 4 layers re-read the
  target KV on every one of its 8 passes (≈ 2.4 ms per step).
- 1K × 64 (28 steps): 20 contain a prefill (122 ms GPU vs 38.6 ms decode-only); prefill is ≈ 30 % of GPU time and runs
  at the GEMM peak; in decode steps the sliding-layer KV reads alone are ≈ 15 ms (64 × 8 MB × 40 layers).
With BF16 weights, activations and KV, the remaining 6–13 % at c = 16/64 is mostly bytes of KV read per step and
prefill FLOPs, both at hardware limits. The one large lever left is an FP8 KV cache (≈ half the attention bytes;
estimated +8–12 % at c = 16/64 and more at 8K), which changes the target's numerics (KV quantization) and would need
an owner decision because v1 claims "same model, same precision"; it also needs `prefill_attn_g4` to read FP8 KV.

**D-093 (2026-11-19) Draft attention window 256: acceptance −10 %, net loss.** `G4_DRAFT_ATTN_WINDOW` (in
`mtp_draft_fp8`) shrinks the draft's sliding-window attention layers so older KV tiles are skipped (target untouched).
First run failed: windowing the head_dim-512 full-attention draft layer compiled a unified_attention variant needing
116 KB shared memory (sm_120 limit 99 KB); full-attention draft layers are now left alone. Pairs `v2-dw8h-dwin256` vs
`v2-lead-dw8h` (n = 2, gates clean): 1K × 16 0.944 / 0.959, 8K × 16 0.962 / 0.970; acceptance 5.95 → 5.36 (1K × 16),
5.77 → 5.29 (8K × 16). The draft uses context beyond 256 tokens; the KV bytes saved do not pay for the lost acceptance.
Not adopted; the switch stays (off). Next at c = 16: depth 10 at exactly 16 requests.

**D-094 (2026-11-19) Depth 10 at exactly 16 requests: +2.2 % at 1K × 16, neutral at 8K × 16; adopted.** Pairs
`v2-dw8h-c16d10` vs `v2-lead-dw8h` (n = 2, gates clean): 1K × 16 1.030 / 1.015 (2 459 / 2 441 tok/s, acceptance 6.40 /
6.35 vs ≈ 5.95); 8K × 16 0.990 / 1.010. `v2-dw8h-c16d10` (depth 12 / 8 / 10 / 8 / 4 at ≤ 4 / 5–15 / 16 / 17–32 / > 32
requests, global split-K threshold 192) is the lead. Next: full confirmation against the article recipe `mtp4` on the
same GPU at all 8 workloads (n = 2 pairs; 8K × 4 on seeds 0, 1, 2 as in the article), replacing the chained
cross-GPU estimates of D-090.

**D-095 (2026-11-19) Campaign limit raised again.** The owner left a further raise to the agent; the project limit is
raised by a quarter so the full confirmation (running), 8K prefill work and a final re-confirmation fit. Per-job
limit unchanged.

**D-096 (2026-11-19) Full confirmation of `v2-dw8h-c16d10` vs the article recipe, all 8 workloads.** Same-GPU pairs
(`mtp4` A vs lead B, ABBA, n = 2 per workload; 8K × 4 on seeds 0, 1, 2 = 6 pairs), every gate clean (near-ties only).
Throughput = B/A (geometric mean) × the article's vLLM figure; p90 TTFT measured directly (mean of B segments).

| workload | B/A | ours tok/s | Backboard | ratio | ours p90 TTFT ms | Backboard | ratio (BB / ours) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1K × 1  | 1.553 | 290.1  | 314.1  | 0.924 | 78 (77–79)       | 70.6   | 0.906 |
| 1K × 4  | 1.480 | 960.6  | 968.7  | 0.992 | 151 (151–151)    | 80.4   | 0.533 |
| 1K × 16 | 1.284 | 2389   | 2636.7 | 0.906 | 213 (193–233)    | 169.3  | 0.793 |
| 1K × 64 | 1.066 | 3873   | 4246.7 | 0.912 | 454 (426–482)    | 367.5  | 0.809 |
| 8K × 1  | 1.437 | 229.4  | 264.4  | 0.867 | 546 (543–549)    | 501.7  | 0.919 |
| 8K × 4  | 1.430 | 565.9  | 616.0  | 0.919 | 856 (659–1 092)  | 565.8  | 0.661 |
| 8K × 16 | 1.278 | 1016   | 1138.5 | 0.892 | 1 424 (1 199–1 648) | 1 040 | 0.730 |
| 8K × 64 | 1.165 | 1257   | 1333.8 | 0.943 | 3 495 (3 356–3 634) | 2 040.3 | 0.584 |

Geometric-mean throughput 0.919 of Backboard's revised engine (v1: ≈ 0.85 of it); 1K × 4 within 1 %. Against
Backboard's 2026-11-09 numbers the lead is ahead on throughput at all 8 workloads (1.04–1.42×). p90 TTFT trails at all 8;
at c ≥ 4 it is dominated by same-step collisions (D-080, D-084, D-091), and at 8K × 4 our runs alternate between one and
two collisions (≈ 665 / ≈ 1 040 ms) where the article recipe has zero or one (725–822 ms) despite a slower single
prefill (≈ 720 vs ≈ 600 ms).

**D-097 (2026-11-19) TTFT anatomy at c = 1 and a GEMM-algorithm lever.** Server histograms (confirmation, 8K × 1):
client mean TTFT 521 ms vs server TTFT 515 / engine prefill 508 ms — host overhead is now ≈ 6–13 ms; p90 546 ms comes
from the longest random prompts (range ratio 0.8). vLLM's Model Runner V2 starts the sampled-token D2H copy before the
drafter (`model_runner.py` 2246–2255, propose at 2308), so drafting is not on the first-token path. 8K TTFT parity
therefore needs ≈ 8 % less prefill compute. GEMM bench at prefill sizes (`gemm_bench --m=…`): linears per forward
54.3 / 62.0 / 63.0 / 63.9 / 458 ms at M = 820 / 900 / 960 / 1024 / 8192 (300–400 TFLOPS vs 427–434 measured peak; tile
quantization makes 900 nearly as slow as 1024). With PyTorch TunableOp (cuBLAS + cuBLASLt algorithm search, `--tunable`):
52.0 / 58.7 / 59.1 / 59.7 / 451 ms (−4 to −7 % at 1K, −1.5 % at 8K; mostly `mlp.gate_up`; different GPU per run). In
serving that is ≈ 4 ms per 1K prefill (1K × 1 TTFT ≈ 78 → 74 vs Backboard 70.6). TunableOp keys exact shapes and
prompt lengths vary, so it needs M bucketing in the linear path; candidate, not yet built. Prefill-attention v4
(global layers, K = V reuse) is being written.

**D-098 (2026-11-19) 8K × 1 profile and prefill attention v4 (K ≠ V).** Torch profile of `v2-dw8h-c16d10` at 8K × 1
(3 s, 101 steps, idle 1.7 %; one 525 ms prefill in the window): decode step ≈ 24.6 ms = target ≈ 17 ms (gate_up
173 µs, down 80 µs, qkv 45 µs, o 27 µs per layer, all at the weight-read floor; LM head 1.38 ms) + 12 draft passes
≈ 7.6 ms (W8A16 linears 0.17 ms, INT4 head 0.11 ms, attention ≈ 0.06 ms, ≈ 0.29 ms of small kernels per pass). Steady
decode ≈ 6.64 / 24.6 ms ≈ 270 tok/s; with ≈ 525 ms of prefill per 1024-token request ≈ 230 tok/s, as measured.
Backboard's 264.4 implies ≈ 300 tok/s of steady decode (if their 8K prefill ≈ 480 ms): a ≈ 0.42 ms draft pass or higher
acceptance, plus a ≈ 9 % faster prefill. Prefill attention v4 (subagent, `a0b7463`): the brief's assumption that the
global layers' K and V are identical is wrong — `attention_k_eq_v` shares the projection only; the cache holds
K = RoPE(k_norm(x·Wk)) and V = v_norm(x·Wk) — so v4 streams K and V chunks through one shared-memory ring
(64-row Q tiles, chunked fp32 output accumulators, heaviest-first order). Quick bench running.

**D-099 (2026-11-19) Prefill attention v4: global layers 1.48×, sliding 1.39×; +3.6 % and −14 ms p90 TTFT at 8K × 1.**
Kernel bench (`prefill_attn_v4_bench`, paged, real shapes, numerics = v2 vs fp32 reference): global 8K
`v4:cs_m64_n64_c64_w4x2_s3` 4.23 ms vs v2 `gl_m32_n32_w2x2` 6.24 ms (260 vs 176 TFLOPS), mixed 4K+2K 3.12 vs 4.49 ms;
sliding 8K `v4:cs_m64_n32_c64_w4x1_s4` 548 µs vs v2 `gl_m64_n32_w4x1` 762 µs (235 vs 169 TFLOPS; vs the `_kvs` variant
652 µs), mixed 413 vs 591 µs. Serving pair `v2-lead-pfa4` (global v4 only) vs `v2-dw8h-c16d10` at 8K × 1 (n = 3, gates
clean): B/A 1.034 / 1.037 / 1.037 (245 vs 236 tok/s); p90 TTFT 538–540 vs 551–556 ms, mean 515–516 vs 527–529 ms.
The throughput gain exceeds what ≈ 16 ms of prefill per ≈ 4.2 s request explains (≈ 0.4 %); consistent across three
pairs, cause not isolated. Next: `v2-lead-pfa4s` (v4 on both layer groups) vs `v2-lead-pfa4`.

**D-100 (2026-11-19) v4 on both attention groups: small extra TTFT gain; `v2-lead-pfa4s` is the lead.** Pair
`v2-lead-pfa4s` vs `v2-lead-pfa4` at 8K × 1 (n = 3, gates clean, a GPU ≈ 9 % slower than D-099's): B/A 1.001 / 1.000 /
1.000; mean TTFT 508.7 / 509.7 / 507.6 vs 513.2 / 512.2 / 511.4 ms (≈ −3.5 ms; the bench predicted ≈ −8.6 ms); p90
noisy (531–542 vs 534–537). `v2-lead-pfa4` vs `v2-dw8h-c16d10` at 8K × 16 (n = 2): B/A 1.004 / 1.006. Lead =
`v2-lead-pfa4s` (v2-dw8h-c16d10 + prefill attention v4 on global and sliding layers). Estimated vs Backboard at 8K × 1:
throughput ≈ 0.90, p90 TTFT ≈ 0.93–0.94.

**D-101 (2026-11-19) Why collisions cost a whole prefill, and a fix that only works in a closed loop.** InferenceX keeps
c requests in flight and sends a replacement as soon as one finishes. During a step that prefills an 8K prompt every
running request still decodes one step, so a request that finishes in step s + 1 instead of step s sends its
replacement only after the step-s replacement's prefill is done. Two requests finishing in the same step s therefore
cost the second replacement a full extra prefill (≈ 1.05 s instead of ≈ 0.55 s at 8K), which is what sets p90 at c ≥ 4.
A scheduler that caps the draft depth of a request that could finish in a step where another request may also finish
would push one of them to s + 1: outputs unchanged, the second replacement starts decoding at the same moment as
before (throughput unchanged), its TTFT ≈ halves, and only the delayed request's last token comes ≈ one prefill step
later. It helps only because the client is closed-loop (arrivals follow completions); with independent arrivals it
just delays the capped request. Not built; owner decision, and it would be disclosed as benchmark-specific if used.

**D-102 (2026-11-19) `prefill_gemm_tune` rejected; numerics changes move acceptance by ±4 % on one seed.** Patch
(subagent, `de7f988`): target prefill linears (M > 512) run through an opaque custom op; TunableOp tunes 60 buckets
(M 640–8192) per weight shape during `profile_run` (≈ 110–125 s per server start; all 60 buckets passed the "share"
check, each exact M reusing its bucket's algorithm without padding). Pair `v2-lead-pgt` vs `v2-lead-pfa4s` at 1K × 1
(n = 3, gates clean): B/A 1.044 / 1.041 / 1.042, but **acceptance 7.41 vs 7.15** with an unchanged step (TPOT × AL
24.2 vs 24.4 ms) and unchanged TTFT (mean 73.0–73.5 vs 71.6–73.0 ms; p90 ≈ 79 both). The throughput gain is a
different greedy trajectory on the seed-0 random prompts (other GEMM algorithms flip near-ties in the prompt's
prefill), not a faster engine; the hoped-for prefill speed-up did not show in TTFT. Not adopted. The 1K × 64 screen was
aborted by Modal queue delay. Consequence for every screen that changes numerics: single-seed throughput ratios carry
≈ ±4 % trajectory noise through acceptance; claims need held-out seeds (as D-096 did at 8K × 4: 1.40–1.46).

**D-103 (2026-11-19) Held-out seeds at c = 1: the lead's gains hold, seed 0 was ≈ 1–3 % favourable.** Pairs
`v2-lead-pfa4s` vs `mtp4` on seeds 1 and 2 (one pair each, gates clean): 1K × 1 1.532 / 1.512 (seed 0, `v2-dw8h-c16d10`,
D-096: 1.553); 8K × 1 1.397 / 1.476 (seed 0 ≈ 1.437 × 1.036 ≈ 1.49). Three-seed means: 1K × 1 ≈ 1.53 → ≈ 286 tok/s
(0.91 of Backboard's 314.1); 8K × 1 ≈ 1.45 → ≈ 232 tok/s (0.88 of 264.4). Seed-to-seed spread ≈ ±3 %; the final
report averages seeds wherever available.

**D-104 (2026-11-19) One draft pass, kernel by kernel (8K × 1 trace), and the custom-kernel plan.** From the torch
trace of D-098 (`…-1644`), one depth-12 draft pass spans 406 µs with no idle gaps: INT4 head scan over all 262 144
vocab rows 110 µs (27 %; 134 MB of INT4 at 1.46 TB/s = 92 µs floor); `gatherTopK` 15 µs + exact rescore 6 µs; 18 W8A16
linear launches ≈ 176 µs (floor for 154 MB of FP8 ≈ 106 µs; the small o_proj / pre-projection launches take 6–9 µs for
2–8 MB, i.e. launch- and tail-bound); 4 attention calls ≈ 53 µs + 4 split-K reductions ≈ 15 µs; ≈ 25 µs of Inductor-fused
norm / GELU·mul / residual kernels and input updates. Plan (two independent kernel efforts): (1) draft head — fuse
the top-k into the scan, and an optional frequency-ordered vocabulary subset (draft-only, acceptance-only effect);
(2) draft layers — one fused W8A16 MLP kernel (gate_up → GELU·mul → down) per layer and RMSNorm folded into the
next linear's prologue, cutting launches and their fixed cost. Target ≈ 250 µs per pass (≈ +6–8 % at c ≤ 4).

**D-105 (2026-11-19) Fused draft MLP: no gain; not screened.** `kernels/draft_mlp_fused.py` (subagent, `dd4def1`;
checked against vLLM v0.33.0: GELU tanh, gate = first half of gate_up, plain `w·x/rms` RMSNorm in the draft). Bench
(`draft_mlp_fused_bench`, CUDA graphs, cold L2, 4 draft layers per pass): unfused gate_up + GELU·mul + down vs fused
"two" (gate_up with GELU·mul epilogue, then down) vs "single" (one launch, block-order spin) µs per pass — M 1: 103.7 /
107.2 / 131.6; M 4: 106.6 / 113.7 / 129.2; M 16: 108.6 / 122.6 / 136.6; M 32: 132.5 / 140.0 / 163.0. The best swept
config saves only 4–8 µs per pass (16.6 at M 32), ≈ 0.4 % of a depth-12 step. The removed launches were not where the
time is: the W8A16 GEMVs are already near their tile floors at these sizes. Norm fold skipped (every draft norm shares
an Inductor kernel with a residual add whose output is still needed). Switch stays (off).

**D-106 (2026-11-19) Fused draft head: no gain on the full vocabulary; a generic vocabulary subset does not pay.**
Bench (`draft_head_scan_v2_bench`, subagent `be69538`, real head, CUDA graphs): full vocabulary, M = 1/4/16: old (scan +
`torch.topk` + rescore) 129.9 / 133.1 / 134.1 µs vs fused (scan + one merge-and-rescore kernel) 130.1 / 129.4 /
131.3 µs — the merge costs what `gatherTopK` did; the v1 scan is already at 89 % of its 94.8 µs floor (`tiled=1`:
92 %, −3 µs). Fused picks identical tokens (fused = old on both test sets). Subsets (rows scanned, M = 1): 32K →
32.6 µs, 64K → 42.2 µs, ≈ 90 µs saved per pass. But at depth 12 acceptance is very sensitive to per-token agreement
(p 0.90 → 0.87 drops the depth-12 expected acceptance ≈ 15 %), so a subset must cover ≳ 99.5 % of generated tokens. A generic subset
(Gemma SentencePiece ids are roughly frequency-ordered; single characters and punctuation sit at ≈ 236 000–238 000)
covers, on held-out seed-1/2 generations: first 64K ids + that block 96.9 %, first 98K + block 98.9 % — not enough.
The benchmark's own generations use only 941 distinct tokens (the model mostly explains that the prompt is random
characters), so a subset fitted to them would cover ≈ 100 %, but that is fitting to the test set; not done. Neither
switch is adopted. With D-105, the draft pass is near its practical floor for exact-output, per-kernel changes; what
is left would need a single persistent kernel for the whole draft model.

**D-107 (2026-11-19) Draft megakernel, first GPU run: works, 0.72× the composition.** Prototype `f0e09da` (subagent):
one persistent Triton kernel, 188 CTAs × 8 warps, 22 phases / 21 software grid barriers, whole draft pass incl. INT4
head + rescore. Byte floor at 1.46 TB/s: 209 µs (M 1, 1K) – 274 µs (M 4, 8K). Bench (`draft_megakernel_bench --quick`,
`…-4240e7`): compiled in 4 s, no hang, counters reset, deterministic; M = 1: composition (serving kernels in one CUDA
graph) 412 µs/pass vs megakernel 572 µs (1K), 414 vs 581 µs (8K). Barriers alone (no work) 104 µs (≈ 5 µs each);
prefetch off 513 µs (L2 prefetch costs ≈ 60 µs); GEMV phases at 2–3× their byte floors (gate_up 30 vs 11.5 µs);
220 registers, no spills, 33 KB shared. The bench's BF16-reference check disagrees equally with the composition and
the megakernel (synthetic target embedding × normalizer 62), so it is being fixed. Iterating on barrier count and
cost, GEMV bytes in flight, and prefetch.

**D-108 (2026-11-19) Draft megakernel v2: barriers fixed, 0.88–0.90× the composition.** `aa848fa`: 9 grid barriers
(21 before) plus per-chunk ready counters, one polling thread per CTA, 3-deep load lookahead, weight prefetch removed.
Bench (`…-b54bc3`, `…-c4bd6a`), M = 1: composition 391 / 413 µs (1K / 8K) vs megakernel 443 / 458 µs; barriers alone
15 µs (was 104); tensor-core GEMVs (`dot=1`) 453 µs, 16-row tiles 466 µs. Per stage (1K): head 164 µs (standalone INT4
scan + rescore ≈ 130 µs; floor ≈ 95 µs), each layer ≈ 70 µs vs a ≈ 31 µs byte floor (in-kernel gate_up 21 µs vs the
standalone W8A16 kernel's 15.5 µs), attention 2–3× imbalanced across CTAs. 230 registers allow only 8 warps per SM,
too few loads in flight for memory-bound GEMVs. Numerics with chained inputs: megakernel vs the FP8 reference rel 0.06–0.07,
closer than the composition (0.09). v3 targets head efficiency, occupancy (fewer registers / more CTAs per SM) and
attention balance; if it cannot beat ≈ 390 µs, fall back to per-layer persistent kernels or stop.

**D-109 (2026-11-19) Draft megakernel v3: first win, 1.06× (1K) / 1.16× (8K) the composition per pass.** `3bbbd63`
(software-pipelined GEMV/head loops `pipe`, attention segments rebalanced, `ctas_per_sm`). Sweep (`…-d5d1b1`, M = 1):
composition 387 / 437 µs (1K / 8K); megakernel default 443 / 457; `pipe=3,stages=3` 402 / 410 (head scan 157 → 123 µs);
`pipe=3,stages=3,dot=1` 610 (255 regs, spills); `pipe=4,stages=4` 402 / 413; `warps=4,ctas_per_sm=2` 398 / 412
(spills); **`warps=4,ctas_per_sm=2,pipe=3,stages=3` 366 / 377 µs** (254 regs, no spills, 2 CTAs/SM). Over 12 draft passes
per step that is ≈ 0.25 ms (1K) / ≈ 0.7 ms (8K) per step, ≈ 1–3 % at c = 1. Still 1.75× the byte floor; head scan
(≈ 123 µs vs ≈ 95 µs) and the layers (≈ 60–70 µs vs ≈ 31 µs) remain the excess. Next: v4 tuning on that config, M = 2/4
correctness and speed, then serving integration if the margin holds at c ≤ 4.

**D-110 (2026-11-19) Where acceptance is lost, and what trees could buy (instrumented serving, 1K × 1).** Patch
`spec_stats` (subagent, `b04b521`), config `v2-lead-stats`, run `…-lead-stats-…-5f47`. Steady benchmark segments
(200 steps each, depth 12): 6.2–7.5 accepted draft tokens per step; the chain breaks before depth 12 in 53–68 % of
steps; per-depth acceptance given the depth was reached 81–100 %. At the first rejected depth the target's token is the
draft's rank-2 candidate in 39–57 % of cases, rank ≤ 4 in 64–73 %, rank ≤ 8 in 77–86 %. The draft's top-1 probability
predicts acceptance strongly (mean 0.978 on accepted vs 0.792 on rejected positions; top decile 92.6 % accepted, lower
deciles 14–53 %). A static tree of leaf siblings (each a single extra verified token, worth +1 token per hit) would
add ≈ +3 % (rank 2) to +5–8 % (rank ≤ 8) tokens per step before verify cost. The larger opportunity is a dynamic tree
(branch only where the draft is unsure, keep drafting down the best branches): the draft's attention reads only the
target's KV (positions do not advance across draft passes, D-107), so drafting k branches is just k rows per pass at
almost the cost of one (memory-bound). The first segment of each server log is warm-up and is excluded.

**D-111 (2026-11-19) Draft megakernel v4 across batch sizes: parked.** `334c37b`, bench `…-62c0a6`: M = 1 1.07× / 1.08×
(1K / 8K; 364 vs 390, 382 vs 413 µs); M = 2 1.01× / 1.20× (425 vs 429, 437 vs 524 µs); M = 4 557 / 605 µs (the bench's
compiled composition hit torch.compile's recompile limit, so no ratio). Correct throughout (no timeouts, counters
reset, closer to the FP8 reference than the composition). Worth ≈ 1–3 % per step at c ≤ 2; parked while tree
speculation (which changes the draft's batch shape) is built.

**D-112 (2026-11-19) Tree speculation phase 1: kernels correct; verify cost sets where trees pay.** Design
`docs/tree_spec_design.md`, kernels `kernels/tree_verify_attn.py`, `kernels/tree_kv_compact.py` (subagent, `548ac44`,
`73c193f`). Bench (`…-tree_verify_attn_bench-99820d`): every variant within 0.0075 of the fp32 reference (both split
modes, mixed batch with shuffled blocks); on a 13-node chain it matches vLLM's 3D / 2D kernels. Attention per forward
(8 global + 40 sliding layers), tree kernel vs vLLM's 13-node chain (ms): 1K c1 — 13 nodes 1.09 vs 0.93, 32 nodes
1.42, 64 nodes 1.69, 96 nodes 1.98; 8K c1 — 1.42 vs 1.36, 2.09, 3.51, 5.77; 1K c4 — 1.66 vs 1.74, 2.21, 3.86, 5.50;
8K c4 — 3.15 vs 3.42, 5.32, 9.76, 14.89. Compaction (`…-tree_kv_compact_bench-11ab73`): bit-exact in NHD and HND,
≈ 7–9 µs per step. Estimate at 1K c1 with 64 nodes: extra ≈ 0.75 ms attention + ≈ 0.8 ms GEMM rows + ≈ 0.3 ms LM head +
≈ 0.5 ms draft rows ≈ +9–10 % per step against the simulated +13–19 % tokens → ≈ +3–9 % net; less at 8K, negative at c ≥ 4.
Trees will be gated to c ≤ 2 (budget smaller at 8K) and a dynamic tree (more accepted tokens per node) is the target.
Phase 2 (engine integration, milestone 1: chain + leaf siblings, no extra draft rows) starts.

**D-113 (2026-11-19) Tree speculation milestone 1 runs end to end; leaf siblings alone break even.** Patches
`tree_spec`, `tree_attn`, `tree_draft`, `tree_draft_graphs` (subagent `3e8733a`, fix `dc850f5`: layer shapes from the
attention layers, not the per-layer HF config). Smoke: starts, captures graphs, tree attention on both layer classes,
compaction over 48 layers / 6 block tables; greedy gate 8/8 probes, divergences all near-ties (k = 4: 7 of 8; k = 2: 5
of 8). Pairs vs `v2-lead-pfa4s` at 1K × 1 (n = 2): `v2-lead-tree1` (chain 12 + rank 2–4 leaves, 48 nodes) **0.973 / 0.972**,
acceptance 7.92 vs 7.41, sibling accepted in 43 % of steps, step ≈ 26.6 vs 24.3 ms; `v2-lead-tree1-k2` (rank-2 leaves, 24
nodes) **1.000 / 1.000**, acceptance 7.81, sibling 26 %, step ≈ 25.6 ms. Token gain matches the D-110 simulation for leaves
(+5–7 %); the verify step costs ≈ +1.35 ms (24 nodes) / +2.4 ms (48 nodes), more than the attention bench alone (≈ +0.3 /
+0.6 ms). Next: profile a tree step, cut the verify overhead, then side chains (simulated +13–20 % tokens).

**D-114 (2026-11-19) Tree step profile: attention splits and host gaps are the overhead.** Torch profile of
`v2-lead-tree1` at 1K × 1 (`…-dabb`): target GPU ≈ 19.4 ms per step vs ≈ 17 ms for the chain. Tree attention
`_tree_attn_partial` 1.48 ms + `_tree_attn_merge` 0.68 ms per step ≈ 2.16 ms vs ≈ 0.9 ms for vLLM's chain kernel (the
2×SMs split rule over-splits 49 rows); GEMMs unchanged; LM head +0.12 ms. GPU idle 5.4 % (chain 1.3 %): ≈ 1.1 ms per
step of gaps before the target forward (after a device-to-device copy, between small elementwise kernels, pageable
host-to-device copies) from the tree hooks' host work. Fixes (device-side metadata, pinned buffers, fewer splits /
fused merge) are expected to move the 48-node tree from 0.97× to ≈ +5 %; side chains follow.

**D-115 (2026-11-19) Tree overhead fixes: the 48-node leaf tree is now 1.017× the chain.** `ea8f37c` (subagent): merge
kernel folded into the last split (atomic counter, graph-safe), split defaults global 8 / sliding 4, tree rows via one
pinned non-blocking copy and none in steady state. Measured from a clean worktree at `ea8f37c`: pair `v2-lead-tree1` vs
`v2-lead-pfa4s` at 1K × 1 (n = 2) **1.017 / 1.017** (was 0.973), acceptance 7.72; gate 8/8 probes, 7 of 8 divergences,
all near-ties (identical prefix 0.53). Profile: GPU idle back to 1.3 %; target GPU 19.1 ms per step (49 tokens); tree
attention 37.8 µs × 48 ≈ 1.8 ms per step vs ≈ 0.9 ms for the chain kernel — split tuning next. Side chains (`3983ad2`,
`G4_TREE_SIDE`: rank-2 sibling + top-1 side chain of length L at every depth, cut at depth 12 → 54 nodes for L = 3,
45 for L = 2; 4 draft rows per pass at c = 1) are screened next.

**D-116 (2026-11-20) Tree side chains: +4.1 % at 1K × 1.** Side chains (`3983ad2`) plus fixes `f800adf` (fused-decode
check moved to propose time), `25bf417` (valid draft ids during graph capture, attention table per shape), `10efa10`
(ineligible tree-budget steps draft the padded 12-chain; logprobs supported on tree steps). Gate (`…-ae50`): 8/8
probes, 4 identical + 4 near-ties. Pairs vs `v2-lead-pfa4s` at 1K × 1 (n = 2): **`v2-lead-tree2` (L = 3, 54 nodes) 1.041 /
1.042**, acceptance 8.08 vs 7.15, step ≈ 26.5 vs 24.5 ms; `v2-lead-tree2-l2` (L = 2, 45 nodes) 1.029 / 1.030,
acceptance 8.13 vs 7.41, step ≈ 25.8 vs 24.3 ms. (The two A runs differ in acceptance, 7.15 vs 7.41, on different GPUs —
greedy trajectories depend on the GPU's reduction order; each ratio is same-GPU.) Article-normalized 1K × 1 ≈ 286 × 1.04
≈ 297 tok/s (0.95 of Backboard's 314.1). Next: 8K × 1 and 1K × 2, longer side chains (node cap 64), dynamic trees.

**D-117 (2026-11-20) Side-chain trees lose at 8K × 1; trees need context-length gating.** Pair `v2-lead-tree2` vs
`v2-lead-pfa4s` at 8K × 1 (n = 2, gate clean): **0.939 / 0.939**, acceptance 7.66 (`…-f444`) — the 8K tree attention
(≈ 3.1 ms per forward at 54 nodes vs ≈ 1.36 ms for the chain, D-112 / sweep `…-11f5c0`) outweighs the acceptance gain.
Trees will switch off above a context-length threshold (`G4_TREE_MAX_CTX`, requested from the subagent), falling back
to the padded 12-chain. The 1K × 2 screen did not run (the shared matrix has no concurrency 2); `configs/matrix/lowconc.yaml`
adds 1K / 8K × 2.

**D-118 (2026-11-20) Dynamic trees: +11 % at 1K × 1; bigger static trees do not help.** Build `2f6e2ea` (bind fix on top
of context gating `101c369`). Gates (`backboard-repro-shared`, 1K × 1): all six new configs pass (8/8 probes, near-ties
only): tree3-l4 (3 identical / 5 near-tie), tree3-s2l2 (4 / 4), tree4-dyn (4 / 4), tree4-dyn-n64 (4 / 4), tree2-dattn (4 / 4),
tree4-dyn-dattn (4 / 4). Pairs vs `v2-lead-pfa4s` at 1K × 1 (n = 2): `v2-lead-tree3-l4` (static, L = 4, 62 nodes) 1.004 /
1.005; `v2-lead-tree3-s2l2` (static, 2 siblings × L = 2, 64 nodes) 0.990 / 0.989; **`v2-lead-tree4-dyn` (EAGLE-2-style,
B = K = 4, 54 nodes) 1.069 / 1.078**, acceptance 8.86; **`v2-lead-tree4-dyn-n64` (64 nodes) 1.112 / 1.106**, acceptance
8.91. At the same 54 nodes and draft cost the dynamic tree beats the static side-chain tree (1.041, D-116). Article-
normalized 1K × 1 ≈ 286 × 1.109 ≈ 317 tok/s vs Backboard's 314.1 (level). The batch was interrupted by a local app crash
after these pairs; the shared-read A/B, 8K × 1 with context gating and concurrency 2 are requeued one at a time.

**D-119 (2026-11-20) Dynamic tree across workloads; shared draft reads rejected.** Pairs (n = 2, one Modal client at a
time after the crash; two orphaned apps from the interrupted batch were stopped and the ledger reconciled):
`v2-lead-tree4-dyn-n64` vs `v2-lead-pfa4s` — 8K × 1 **0.998 / 0.994** (context gating at 3072 turns trees off: no cost);
1K × 2 (`lowconc`) **1.057 / 1.054**; 8K × 2 1.029 / 1.028. `v2-lead-tree4-dyn-dattn` vs `v2-lead-tree4-dyn` at 1K × 1:
0.982 / 0.981 — routing the draft's rows through the tree kernel is slower than vLLM's unified_attention re-reading from
L2; not adopted. Open: trees at c = 3–4 with a smaller budget (1K × 4 is a benchmark point), and a small tree
(≈ 25 nodes) at long context instead of none.

**D-120 (2026-11-20) Trees at c = 3–4: +1.5 % at 1K × 4; no tree at long context.** `abf2379` (mid-context budgets
select their own top-N dynamic tree; tree batch cap from the table). Gates pass (8/8 probes, near-ties only). Pairs vs
`v2-lead-pfa4s` (n = 2, one client at a time): `v2-lead-tree5-c4n25` (dynamic tree 64 / 45 / 25 nodes at 1 / 2 / 3–4
requests, chain above 3072 tokens) at 1K × 4 **1.019 / 1.011**; `v2-lead-tree5-c4n32` 1.000 / 1.002; `v2-lead-tree5-long`
(25-node tree above 3072 tokens instead of the chain) at 8K × 1 0.989 / 0.988 — long contexts stay on the chain.
**Lead = `v2-lead-tree5-c4n25`.** Estimated article-normalized vs Backboard: 1K × 1 ≈ 1.01, 1K × 4 ≈ 1.01; other points as
D-096/D-103/D-100. A full re-confirmation of the lead at all 8 workloads follows.

**D-121 (2026-11-20) Campaign limit raised for the final confirmation.** The owner asked to raise the limit if needed;
it is raised by a fifth so the re-confirmation of the tree lead, the split c = 1 runs and the 8K × 4 fix fit. Per-job
limit unchanged.

**D-122 (2026-11-20) Owner: build and test everything left.** The owner asked for every remaining lever to be built and
tested: the closed-loop collision-staggering scheduler (D-101; to be labelled benchmark-specific wherever it is
reported), self-distillation of the MTP draft on the target's own outputs from general prompts (never benchmark
prompts), and the final write-up. The project limit is raised again for the draft training runs. Per-job limit unchanged;
training jobs may need their own launcher with a separate per-job cap.

**D-123 (2026-11-20) Confirmation reruns of `v2-lead-tree5-c4n25` at c = 1 and 1K × 4.** Same-GPU pairs vs `mtp4`
(ABBA, gates clean, one Modal client at a time after the crash): 1K × 1 seeds 0 / 1 / 2 **1.678 / 1.681 / 1.683**
(two pairs each, spread < 0.5 %) → ≈ 314 tok/s, **level with Backboard's 314.1**; 1K × 4 seed 0 1.423 / 1.422 → ≈ 923
(0.95; earlier pairs 1.43–1.46); 8K × 1 seeds 0 / 1 / 2 1.352 / 1.334 / 1.478 → ≈ 222 tok/s (0.84; D-103's pfa4s seeds
were 1.40–1.49 on other GPUs, trees are off at 8K, so the difference is GPU-to-GPU spread). p90 TTFT B/A 0.77–0.84
at c = 1 and 0.88 at 1K × 4.

**D-124 (2026-11-20) Distilled draft `sd1` rejected: slower on chat-templated prompts.** Gate passes (8/8 probes,
3 identical / 5 near-tie). Pairs `…-tree5-c4n25-distill` vs `…-tree5-c4n25` (seed 0, n = 2): 1K × 1 0.938 / 0.938,
8K × 1 0.988 / 0.987, 1K × 16 0.924 / 0.925, 8K × 64 0.987 / 0.989. The offline gain was on raw text (+77 %) and flat
on chat-templated text (D-122); serving uses the chat template, and the fine-tune lowered acceptance on it. Not adopted.

**D-125 (2026-11-20) Collision-staggering scheduler rejected: no reliable p90 TTFT gain.** `…-tree5-c4n25-stag` vs
`…-tree5-c4n25` (`G4_STAGGER_FINISH=1`, benchmark-specific by design). Throughput unchanged (0.990–1.032). p90 TTFT B/A
per pair: 8K × 4 (seeds 0–2) 1.09 / 0.98, 0.97 / 1.03, 1.70 / –; 1K × 4 0.98 / 0.75; 1K × 16 0.76 / 0.96; 8K × 16
0.71 / 1.02; 1K × 64 1.10 / 1.10; 8K × 64 1.08 / 1.00. Collision counts stay bimodal run to run, so p90 moves by
±30 % either way and the mean effect is nil at c = 4–16 and negative at c = 64. Not adopted; p90 TTFT at c ≥ 4 remains
the open gap.

**D-126 (2026-11-21) Admission hold (`admit_wait`): the c >= 4 TTFT gap was a one-step admission lag.** 1K × 4 TTFTs of
the lead were a tight 106–114 ms after the first burst (73 ms at c = 1). With sync scheduling `EngineCore.step` schedules
step N+1 as soon as step N's outputs are queued; the closed-loop client sends the replacement only after receiving the
last token, so it always arrives during N+1 and waits a whole decode step. At 8K the same lag turns finishes in adjacent
steps into prefill collisions (the replacement of the first finisher misses the second's last decode step and the second
replacement then waits behind its 525 ms prefill), which D-101 had attributed to same-step finishes only. Patch
`admit_wait` (`2690693`, `66adbec`; `vllm/v1/engine/core.py`): after a step that finished n requests, wait up to
`G4_ADMIT_WAIT_MS` on the input queue for n arrivals (only with <= 64 running, nothing waiting). Output-neutral;
**closed-loop-dependent** (helps when arrivals follow completions). Arrival latency measured by the patch: 1K 4–8 ms,
8K 8–16 ms (max 25). Pairs vs `v2-lead-tree5-c4n25` (seed 0 unless noted, n = 2; gates near-tie only):
`aw10` 1K × 4 median TTFT 0.75 / 0.75, p90 0.94 / 0.93 (steady TTFT 77–88 ms; p90 then set by one same-step pair);
`aw4` no effect (arrivals take longer); `aw10s` (+ `stagger_finish`) 1K × 4 p90 0.67 / 0.47; 8K × 4 (seeds 0–2) no change
(10 ms times out at 8K). **`aw30s`** 1K × 4 p90 0.55 / 0.57, tok/s 1.02; 8K × 4 seeds 0 / 1 / 2 p90 0.98 / 1.05,
0.56 / 0.89, 0.57 / 0.97 vs the lead's own collision draws, absolute p90 575–601 ms in 5 of 6 segments (one 1007 ms
collision), seed mean ≈ 590 ms (Backboard 565.8); tok/s 0.97–1.02.

**D-127 (2026-11-21) Token budget 8704 and the hold at c = 16 / 64.** Open-source survey (subagent): vLLM charges running
decodes (1 + spec tokens + draft slots each) against `max_num_batched_tokens` before prefills, so with 8192 the longer
8K prompts (6.5K–8.2K) split and the remainder waits a step. 8704 = 8192 + the largest decode charge, still below two
long prompts. `b8704` alone at 8K × 64: tok/s 1.001 / 1.002, p90 0.87 / 1.06 (noise). **`aw30s-b8704`** vs the lead:
8K × 16 p90 1559 / 1211 → **669 / 666 ms** (Backboard 1040), tok/s 0.984 / 0.985; 8K × 64 p90 3902 / 3481 → **2450 / 1858**
(Backboard 2040.3), tok/s 0.986; 1K × 16 p90 228 / 227 → **198 / 193** (Backboard 169.3), tok/s 0.995 / 0.980; 1K × 64 p90
483 / 608 → **273 / 348** (Backboard 367.5), tok/s 0.968. The throughput cost is the GPU idle while replacements arrive
(≈ 6–12 ms per completion). Async scheduling would hide it but D-067 measured no throughput gain from async here and one
step of admission lag, so it is not pursued.

**D-128 (2026-11-21) `prefill_cap`: at most N new requests per step, only at low load.** Patch `prefill_cap`
(`scheduler.py` WAITING loop; `G4_PREFILL_CAP`, `G4_PREFILL_CAP_MAX_LOAD`). With the hold (D-126) the 1K × 16 p90 was set
by the first burst (16 of 160 samples: 9 prompts per 576 ms step, the rest at 967 ms). Pairs vs `aw30s-b8704` (n = 2):
cap 1 at 1K × 4 p90 0.89 / 0.87 (88–89 ms); cap 1 at 1K × 16 p90 0.93 / 0.74, cap 2 0.73 / 1.02 (mean TTFT 145 vs 155 ms);
cap 1 at 1K × 64 p90 1.06 / 1.16 (worse: a 64-prompt burst admitted one at a time takes 5.8 s and steady arrivals
queue). Adopted: cap 2 while running + waiting <= 16. Throughput 0.98–1.01. Modal selftest after the patch: 339 passed,
168 skipped.

**D-129 (2026-11-21) Confirmation of `v2-lead-tree5-c4n25-aw30s-b8704-pc2l16` vs `mtp4`, all 8 workloads.** Same-GPU
pairs (ABBA, n = 2; 8K × 4 seeds 0–2 = 6 pairs), gates near-tie only. Throughput = B/A × the article's vLLM figure;
p90 TTFT measured directly (mean of B segments, seed means for 8K × 4).

| workload | B/A | ours tok/s | Backboard | ratio | ours p90 ms | Backboard | ratio (BB / ours) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1K × 1  | 1.656 | 309.4 | 314.1  | 0.985 | 81 | 70.6 | 0.870 |
| 1K × 4  | 1.438 | 933.3 | 968.7  | 0.963 | 86 | 80.4 | 0.932 |
| 1K × 16 | 1.275 | 2372  | 2636.7 | 0.900 | 126 (154 / 99) | 169.3 | **1.339** |
| 1K × 64 | 1.040 | 3781  | 4246.7 | 0.890 | 317 (338 / 296) | 367.5 | **1.159** |
| 8K × 1  | 1.357 | 216.5 | 264.4  | 0.819 | 530 | 501.7 | 0.947 |
| 8K × 4  | 1.431 | 566.3 | 616.0  | 0.919 | 586 (580–592) | 565.8 | 0.966 |
| 8K × 16 | 1.279 | 1017  | 1138.5 | 0.893 | 609 | 1040.0 | **1.707** |
| 8K × 64 | 1.173 | 1265  | 1333.8 | 0.949 | 3102 (3678 / 2525) | 2040.3 | 0.658 |

p90 TTFT now beats Backboard at 3 points and is within 7 % at 4 more (vs 0.53–0.92 everywhere in D-096); 8K × 64 stays
behind and noisy (1858–3678 ms across D-127 / D-129 segments). Throughput geometric mean 0.914; the hold costs ≈ 1–3 % at
c >= 16, and 8K × 1 B/A (1.357) is at the low end of its GPU-to-GPU range (1.33–1.49, D-103 / D-123). TTFT gains from
`admit_wait` and `stagger_finish` are closed-loop-dependent and are reported as such.

**D-130 (2026-11-21) Ranked staggering for long prompts: adopted (`…-pc2l16-rk4k` is the lead).** `stagger_finish` option
`G4_STAGGER_FINISH_RANKED=1`: the k-th of several possible finishers (by remaining length) keeps r − k − 1 drafts, so
finishers leave one per step instead of being held one step and colliding again at r = 1 (8K × 64 counters: up to 6–7
finishers per step, 45–69 unholdable). Pairs vs `…-pc2l16` (n = 2): all prompts ranked (`-rk`): 8K × 16 p90 596 / 595 vs
597 / 1102 ms; 8K × 64 3081 / 1920 vs 2536 / 2485; 1K × 64 p90 1.60 / 0.88 (worse: at 1K several replacements share a
prefill step, ranking only delays). Ranking limited to prompts >= 4096 tokens (`-rk4k`, `G4_STAGGER_FINISH_RANKED_MIN_PROMPT`):
identical to `-pc2l16` at 1K; 8K × 4 seeds 0–2 p90 579 vs 581 ms (no collisions left either way); 8K × 64 seed 1
1554 vs 1573, seed 2 1728 vs 2141. Three-seed 8K × 64 means ≈ 1930 vs 2075 ms (noise-level gain), throughput 0.98–1.02.
Seed 0 (the benchmark seed) is the hardest of the three at 8K × 64 (1.9–3.7 s across runs vs 1.3–2.5 s for seeds 1–2).

**D-131 (2026-11-21) DFlash drafter rejected (offline, branch `exp/dflash-offline` a2ef92f).** `z-lab/gemma4-12B-it-DFlash`
(5-layer block-diffusion drafter on target layers 1/10/19/27/36/45, block 16) reproduced from z-lab/dflash@07ebd93 and
replayed on the exact InferenceX seed-0 prompts (8 per ISL, chat template, 512 greedy BF16 tokens; subagent). Tokens per
verify step incl. bonus, 1K / 8K: DFlash k = 4 2.99 / 3.18, k = 8 3.44 / 3.68, full block 3.55 / 3.80; MTP chain depth 4
3.83 / 3.73, depth 8 5.09 / 4.87, depth 12 5.59 / 5.30 (same replay; serving depth 12 ≈ 6.5–7 over full outputs). DFlash
gains nothing past k = 8 (1–3 % of steps accept the whole block vs 14–17 % full-depth for MTP). Draft pass (BF16, graphs)
2.2 / 2.6 ms at batch 1 (1K / 8K ctx) + 1.35 ms LM head, 4.3 / 7.3 ms at 16, 11.9 / 23.9 ms at 64. At 8K × 1 that is
≈ 5.5 ms per token vs ≈ 4.6 for the MTP chain (even a free draft only ties); at c >= 16 the verify is compute-bound and
MTP accepts more per verified token. Not ported.

**D-132 (2026-11-21) Where throughput goes at high concurrency and long context (torch profiles of the lead).**
1K × 64 (`…-0664`): GEMM 69 %, attention 21 %; decode-only step ≈ 39 ms GPU. The sliding-window KV read (40 layers × 64
requests × 1024 tokens × 8 KB ≈ 21 GB) is ≈ 15.8 ms at 1.46 TB/s and measured ≈ 16 ms; the 320-row verify GEMMs are at
the compute floor: no kernel slack at 1K × 64. 8K × 16 (`…-c1ac`): decode-only step 28.8 ms GPU, prefill steps ≈ half of
all GPU time; target global-layer attention (q_len 11, 16 q heads on 1 KV head, head_dim 512) 508 µs per call vs a
≈ 200–270 µs floor, sliding 137 vs ≈ 92 µs, draft attention at its floor; 8K prefill linears run at the measured
427 TFLOPS peak (D-097). The largest gap is 8K decode at low concurrency (per output token 4.6 ms at 8K × 1 vs 3.15 ms
at 1K × 1), where trees are gated off above 3072 tokens because tree verify attention costs ≈ 3.1 ms per forward at
8K (D-117) vs an ≈ 0.8–1 ms ideal. Next: a packed-head split-K long-context attention for tree verify and global-layer
chain verify (subagent, branch `perf/longctx-tree-attn`).

**D-133 (2026-11-22) Long-context tree/verify attention kernel (`tva`): trees pay at 8K; `…-rk4k-tva` is the lead.**
Subagent branch `perf/longctx-tree-attn` (`6b2d7c3` kernel `kernels/tree_ctx_attn.py`, Gluon sm_120 on the v4 prefill
design: a request's nodes × heads packed into 16/32/64-row Q tiles kept in shared memory, cp.async K/V ring, context
split across programs, tree keys with the ancestor mask (or causal for chains) on the last split, last-arriving program
merges: one launch, graph-safe; all variants within 0.0075 of fp32), wiring `545f02c` (`G4_TREE_TVA`, `G4_TVA_CHAIN` for
chain verify at >= 4 requests and q_len <= 16), merged as `a92b5fa`. Bench per forward (cold KV, `…-acc008`): tree 8K × 1
65 nodes 1.92 ms vs 3.17 (Triton tree kernel), 8K × 4 25 nodes 2.61 vs 5.05, chain 8K × 16 6.27 vs 9.73 (vLLM), 8K × 64
20.9 vs 24.2; vLLM's split-K stays faster for a single chain. Config `…-rk4k-tva`: trees at every context length
(`G4_TREE_MAX_CTX` lifted) on the new kernel + chain path. Gate near-tie only (4 / 4). Pairs vs `…-rk4k` (same GPU, n = 2):
8K × 1 seed 0 **1.176 / 1.185** (acceptance 8.70 vs 6.34), seed 1 1.167 / 1.178, seed 2 1.096 / 1.095; 8K × 4 seeds 0–2
1.053 / 1.050, 1.079 / 1.073, 1.082 / 1.107; 8K × 16 1.039 / 1.045; 8K × 64 1.012 / 1.013; 1K × 1 1.013 / 1.011; 1K × 4
1.038 / 1.038; 1K × 16 1.042 / 1.037; 1K × 64 1.014 / 1.004. p90 TTFT unchanged within noise.

**D-134 (2026-11-22) Closed-loop patches removed (owner's call); generic lead `v2-lead-tree5-c4n25-b8704-pc2l16-tva`.**
The owner does not want results that depend on the client's closed loop, so `admit_wait` (D-126) and `stagger_finish`
(D-101, D-130) are out of the lead (patches stay in the tree, unused). The lead keeps only arrival-independent changes:
trees at every context on the tva kernel (D-133), token budget 8704 (D-127), `prefill_cap` 2 at load <= 16 (D-128). The
running confirmation of the closed-loop config was stopped (orphaned app stopped, ledger reconciled). Confirmation vs
`mtp4` (same-GPU pairs, n = 2, 8K × 4 seeds 0–2; gates near-tie only), throughput = B/A × the article's vLLM figure,
p90 TTFT measured:

| workload | B/A | ours tok/s | Backboard | ratio | ours p90 ms | Backboard | ratio (BB / ours) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1K × 1  | 1.683 | 314.3 | 314.1  | **1.001** | 80 | 70.6 | 0.886 |
| 1K × 4  | 1.529 | 992.6 | 968.7  | **1.025** | 167 | 80.4 | 0.481 |
| 1K × 16 | 1.346 | 2505  | 2636.7 | 0.950 | 225 | 169.3 | 0.753 |
| 1K × 64 | 1.086 | 3948  | 4246.7 | 0.930 | 553 (603 / 504) | 367.5 | 0.664 |
| 8K × 1  | 1.606 | 256.3 | 264.4  | 0.969 | 533 | 501.7 | 0.941 |
| 8K × 4  | 1.545 | 611.5 | 616.0  | 0.993 | 773 (612–1070) | 565.8 | 0.732 |
| 8K × 16 | 1.341 | 1066  | 1138.5 | 0.936 | 1504 | 1040.0 | 0.692 |
| 8K × 64 | 1.202 | 1298  | 1333.8 | 0.973 | 3125 (2484 / 3765) | 2040.3 | 0.653 |

Throughput geometric mean 0.972 (best so far). p90 TTFT at c >= 4 is back to the one-step admission lag and prefill
collisions; Backboard's 1K × 4 p90 (80.4 ≈ its c = 1 70.6 + 10 ms) implies its engine admits a replacement into the
very next step, i.e. emits the finishing token before the next step is scheduled.

**D-135 (2026-11-22) Generic levers after D-134: what is left is small.** (1) TTFT path, 1K × 1 profile (`…-64bf`): an
858-token prefill step is 61 ms on the GPU, ≈ 50 ms of it GEMMs at 350–386 TFLOPS (≈ 85–90 % of the measured 427 TFLOPS
peak; gate_up 25.2 ms, o + down 17.1, qkv 7.3), attention 3.9, gelu·mul + norms ≈ 3 ms; the first token leaves after
sampling (vLLM 0.33's `sample_tokens` starts the D2H copy before launching the drafter and the single-GPU executor
waits only for that copy), the ≈ 7 ms draft runs after it; host admission ≈ 4 ms. At c >= 4 the replacement request
arrives after the next step has started (client round trip 4–8 ms at 1K, 8–16 ms at 8K), which only an admission hold
fixes (rejected, D-134). Fusing gelu·mul / norms into the GEMMs would save ≈ 3 ms at 1K and ≈ 20–25 ms at 8K but needs a
custom GEMM matching cuBLAS on sm_120. (2) Backboard's posts describe no engine internals beyond the 4-bit shortlist +
BF16 rescore (subagent read). (3) Chain depth above 32 requests (vs `…-tva`, n = 2): depth 5 1K × 64 1.008 / 1.011,
8K × 64 1.003 / 1.004; depth 6 1K × 64 0.981 / 0.992; not adopted (within noise). (4) Host gaps at 1K × 64 (stack
profile `…-a840`, analysed remotely with `kernels/trace_prelaunch.py`): steps launch their first kernel within 0.1 ms and
in-step launch gaps are <= 2.7 ms with the CPU ahead of the GPU; the GPU idles 4–6 ms before each mixed step, of which
only ≈ 1 ms is visible Python work (KV slot allocation, cached-request data), the rest profiler/thread overhead; the
unprofiled idle is ≈ 2–4 % at 1K × 64 only.

**D-136 (2026-11-22) Fused gate_up + GELU_tanh·mul prefill GEMM (`fused_mlp`): adopted; lead `…-pc2l16-tva-fmlp`.** A CuTe
sm_120 kernel computes gate_up on an interleaved weight and applies GELU_tanh·mul in the epilogue, so the 2 × 15360-wide
intermediate never reaches HBM (`kernels/`, patch `fused_mlp`). Kernel lab: 1.05–1.08× cuBLAS + gelu_mul at M >= 1024.
Below the fused threshold the patch runs cuBLAS on the interleaved weight plus a Triton GELU·mul; its first version lost
≈ 1.8 % decode TPOT at 8K × 4 (pair 0.979 / 0.963) because `do_not_specialize` stopped Triton from vectorising the small-M
kernel (7.7 vs 2.8 µs at 100 rows); removing it puts 4–512 rows within ±1 % of upstream under CUDA graphs (6 % faster at
768). Gate passes (probes 8/8; 4/8 prompts identical, the rest near-ties <= 0.25 nats, as the lead). Pairs vs
`…-pc2l16-tva`, same GPU, ABBA, B/A throughput (p90 TTFT): 8K × 1 1.027 / 1.024 (0.965 / 0.971), 1K × 1 1.019 / 1.015
(0.954 / 0.971), 1K × 64 1.011 / 1.001 (0.878 / 0.766) [before the small-M fix, which only touches decode]; after it 8K × 4
n = 4 1.027 / 1.016 / 1.017 / 1.004 (TPOT 0.969–0.991; p90 TTFT noisy, 0.55–1.00), 1K × 4 n = 2 1.037 / 1.029 (TPOT 0.973 /
0.982; mean TTFT 1.022 / 1.008, the one metric not better). Pairs `results/pairs/20261122T2146…`–`20261123T0015…`.
Remaining points (n = 2, B/A throughput; mean TPOT): 1K × 16 1.003 / 1.004 (0.999 / 1.002), 8K × 16 1.006 / 1.013 (0.988),
8K × 64 1.018 / 1.023 (0.984 / 0.979); every point >= 1. Chained on D-134 (estimate, not a direct confirmation), the
article-normalized throughput vs Backboard: 1K × 1 1.02, 1K × 4 1.06, 1K × 16 0.95, 1K × 64 0.94, 8K × 1 0.99, 8K × 4 1.01,
8K × 16 0.95, 8K × 64 0.99; geomean 0.988 (D-134: 0.972).

**D-137 (2026-11-23) Campaign limit raised to beat every point.** The owner asked to beat Backboard at every workload and
approved a higher project limit for it; per-job limit unchanged. Changes stay generic (no closed-loop scheduling, D-134).

**D-138 (2026-11-23) Host overhead is gone; what remains is kernel time (branch `perf/close-gaps`).** Unprofiled step timing
(patch `step_timing`, two CUDA events per step, `…-fmlp-st-…-787c`): GPU idle before each step ≈ 0.01 ms at 1K × 16, 1K × 64
and 8K × 16; decode-only steps take 34.5 ms (16 requests) and 49.9 ms (64) of GPU time. 1K × 16 decode step (profile
`…-fcd7`, `kernels/trace_steps.py`): target linears 17.6 ms (weight-read floor 14.8), tva attention 4.9, draft ≈ 7.2 (its
attention 3.3, near the KV-read floor), verify LM head ≈ 1.5. 1K × 1 TTFT: ≈ 5.5 ms outside the engine (frontend/IPC ≈ 3.8,
client/HTTP ≈ 1.7), the rest the prefill step. `prefill_gemm_tune` at 128 < M <= 512 (`dgt`): 1K × 64 1.005 / 1.003, 1K × 16
1.007 / 0.989; not adopted.

**D-139 (2026-11-23) Verify-size GEMMs: fused_mlp small-M band adopted (`…-tva-fmlp-sm`).** CuTe sm_120 lab vs cuBLAS 13.10
(`results/kernels/20261123T043219Z-verify_bench-7cd162`, CUDA graphs, cold weights): best variant per shape saves 4.8 / 8.3 /
4.7 / 1.1 / 0.5 / 0 % of the linear time per forward at M = 80 / 128 / 176 / 256 / 320 / 400; only fused gate_up on a
64 × 128 tile (1.09× at 176) and split-K o_proj (1.11× at 176) win at serving sizes, so no dense GEMM is served.
`G4_FUSED_MLP_SMALL=72-192` runs the fused MLP with the 64 × 128 × 64 tile in that row band. Gate passes (near-ties only).
Pairs vs `…-tva-fmlp`: 1K × 16 1.016 / 1.017, 8K × 16 1.009 / 1.009, 1K × 64 0.998 / 1.007 (320 rows, outside the band),
1K × 1 1.002 / 1.000, 8K × 4 1.030 / 1.008. **Lead = `…-tva-fmlp-sm`.** Chained estimate vs Backboard: 1K × 16 ≈ 0.97,
8K × 16 ≈ 0.95, 1K × 64 ≈ 0.94.

**D-140 (2026-11-23) FP8 copy of the draft's shared sliding KV (`draft_kv_fp8`): adopted (`…-fmlp-sm-dkv8`).** Draft pass
breakdown (`kernels/trace_draft.py`): at 64 requests a step's 4 passes cost 7.16 ms, attention 4.84 of it, because all 3
sliding draft layers read the target's last sliding layer (46): 3 × 512 MB per pass at the HBM floor; head scan 0.74,
linears ≈ 1.2. L2 ordering / evict hints: ≈ 0 %. `G4_DRAFT_KV_FP8` keeps an e4m3 copy of layer 46's KV (written with every
target KV write and tree compaction) that draft passes read at >= 5 requests and <= 8 query tokens; the target's KV and
attention stay BF16, so only acceptance can change (3.21 vs 3.20 at 1K × 64). Needs `--gpu-memory-utilization 0.865`
(3.3 GiB copy). Gate: near-ties only. Pairs vs `…-fmlp-sm`: 1K × 64 1.032 / 1.027, 1K × 16 1.034 / 1.026, 8K × 16 1.000 /
1.008, 1K × 1 1.001 / 0.999, 8K × 4 1.004 / 1.017. **Lead = `…-fmlp-sm-dkv8`.** Chained vs Backboard: 1K × 64 ≈ 0.97,
1K × 16 ≈ 1.00, 8K × 16 ≈ 0.95 (the unshared head_dim-512 layer dominates at 8K).

**D-141 (2026-11-23) FP8 draft KV for the full shared layer too (`…-dkv8a`): adopted; draft head scan and linears at the
floor of what serves today.** `G4_DRAFT_KV_FP8=all` adds an FP8 copy of the head_dim-512 shared layer, read only on 3D
split-K draft calls (the 2D FP8 variant needs 115 KB of shared memory, over sm_120's 99 KB; with the full-group threshold
192 that covers every chain draft pass up to 192 requests); GPU memory utilization 0.83. Pairs vs `…-dkv8` (n = 2, near-ties
only): 8K × 16 1.010 / 1.007, 8K × 64 1.006 / 1.005, 1K × 1 1.004 / 1.000, 8K × 4 0.996 / 0.988 (never reads the copy;
noise or the extra KV writes). **Lead = `…-fmlp-sm-dkv8a`.** Head scan at 64–128 rows: no config beats the default (181 µs
at M = 64). Draft linears at M = 64: cuBLAS BF16 258 µs vs W8A16 302, FP8×FP8 333 (578 with activation quantization).
Torch-dependent patch tests now run in the vLLM image (`kernels/engine_tests.py`, 9 passed).

**D-142 (2026-11-23) Prefill cap 1 without the hold: rejected.** `…-dkv8a-pc1` (`G4_PREFILL_CAP=1`, load <= 16) vs
`…-dkv8a`, same GPU, ABBA, n = 2, near-ties only. B/A throughput: 1K × 4 0.998 / 0.997, 8K × 4 1.002 / 1.013, 1K × 16
0.989 / 1.000. p90 TTFT ms (A → B): 1K × 4 116.9 → 151.8 and 156.1 → 156.8; 8K × 4 957 → 1040 and 1044 → 954; 1K × 16
215 → 239 and 174 → 234. Mean TTFT is unchanged (118 ms at 1K × 4); admitting one prompt per step only reorders
colliding prefills, and at 1K × 16 it costs p90. D-128's 88 ms came from the (rejected) admission hold, not the cap.

**D-143 (2026-11-23) Target LM head (`verify_head`): exact softcap table + certified INT8 scan; adopted
(`…-dkv8a-lmhq`), mainly for 1 request.** Sampling mode: the InferenceX client's vLLM backend sends `temperature: 0.0` and no
logprobs (`third_party/inferencex/.../backend_request_func.py`), which overrides the server's generation_config default
(temperature 1, top_k 64, top_p 0.95); verification needs only the argmax. Two parts, hooked on the target's
LogitsProcessor instance so `gemma4_mm`'s suppress_tokens still runs (suppressed ids are also kept out of the scan):
(1) `G4_VERIFY_HEAD_LUT`: the softcap's three BF16 passes become one pass through a table of the upstream ops,
bit-identical on all 65536 BF16 patterns, any sampling mode. (2) `G4_VERIFY_HEAD_Q=int8` at <= 104 logits rows of argmax-only
batches: INT8 (group 128) weight-only scan, top 32 by upper bound q + ||x|| (||w - w^|| + fp32 accumulation slack), exact
BF16 rescore, certificate, device-gated BF16 fallback for rows that fail (no host sync). Certificate lab
(`…-verify_head_cert-1fb107`, real hidden rows, top 32): INT8 g128 weights 6144 / 6144; per-row FP8 / INT8 weights 96 / 95 %;
activations quantized too (FP8 / INT8): 88 / 69 %, so no FP8 / INT8 MMA and no win once compute-bound. Kernel lab
(`…-verify_head_q_bench-cbb0a9`, CUDA graphs, head + softcap, us): upstream -> table / scan: M = 1 1395 -> 1392 / 762; 32 1409
-> 1386 / 806; 65 1498 -> 1460 / 950; 100 1558 -> 1499 / 1036; 176 1802 -> 1624 / 1467; 320 2671 -> 2208 / 2658 (512 rows only in the
first kernel version, slower than upstream). 10240 / 10240 argmaxes equal, 10231 certified, forced fallback 96 / 96. The crossover is 104 rows, not
176: a failing row costs a full weight read. In serving (1K x 4, `…-lmhq-st`, G4_VERIFY_HEAD_STATS) 0.34 % of rows are
uncertified (471 / 139834), 3.7x the lab's 0.09 %, because the lab rows all lie on the greedy trajectory: about a third of
a failing row per ~100-row step, which is the likely reason 4 requests gain less than the kernel saving (not measured
separately). Gate: probes 8/8, 4/8 identical, 4 near-ties <= 0.25 nats, as the lead; the gate's logprobs requests
keep the scan off, so `runner` now adds an ids-only pass (`greedy_ids`): same verdict, and B's tokens equal A's on 8/8
prompts in both passes of every pair; the statistics run shows the ids-only pass on the scan and the logprobs pass on the table. Pairs vs
`…-dkv8a` (same GPU, AB + BA, n = 2, 8K x 16 n = 4), B/A throughput (p90 TTFT): 1K x 1 1.028 / 1.015 (0.998 / 0.991),
8K x 1 1.026 / 1.014 (0.999 / 1.007), acceptance identical; 1K x 4 1.008 / 1.011 (0.740 / 1.012), 8K x 4 1.005 / 0.994
(1.008 / 0.996); 1K x 16 1.012 / 1.007 (0.968 / 0.779; acceptance +0.7 % in the first), 8K x 16 0.996 / 0.999 / 1.013 / 0.996 (0.985 / 1.022 /
1.384 / 0.706), 1K x 64 1.001 / 1.005 (1.000 / 0.998). Only 1 request is clearly beyond noise (mean 1.02 at both lengths,
the kernel saving); 1K x 4 / x 16 are positive in both trials but within ~1 %; 8K x 4, 8K x 16 and 1K x 64 are ties: the table's
0.2-0.5 ms did not show there, so this closes neither the 1K x 64 nor the 8K x 16 gap. p90 TTFT at 4 and 16 requests swings
both ways between trials (noise). 8K x 64 not run. First attempt (`…-pair-…-04db`) invalid: B crashed at startup on a swapped argument that the
unit test's stand-in had wrong too; a test against the installed LogitsProcessor now covers it. Costs 1 GiB of KV pool. Not tried: larger shortlist
/ more candidates per tile / group 64 to cut the fallback rate.

**D-144 (2026-11-23) Just-in-time scheduling (`late_sched`) rejected.** Patch on `engine/core.py` (env `G4_LATE_SCHED_MAX_MS`): keep
taking arrivals while the GPU still runs the previous step's drafter, then schedule; the hold adapts per running-request
bucket. Pairs (same GPU, AB + BA, seed 0, n = 2; B = `…-dkv8a-lmhq-ls`; A = `-ls0`, measure only, at 1K x 4 and 1K x 64, the
lead at 1K x 16), B/A throughput (mean TTFT) (p90 TTFT): 1K x 4 1.024 / 1.000 (1.004 / 1.028) (1.069 / 1.433); 1K x 16 0.983 / 0.991
(1.027 / 1.007) (1.036 / 0.816); 1K x 64 1.001 / 0.997 (1.010 / 0.992) (1.284 / 1.100). No throughput or TTFT gain, a loss at 1K x 16. The 1K x 4
1.024 came from a slow control segment (989 vs 1009 tok/s in the other trial). The adaptive hold settled at 3.5 ms (1K x 4), 3.3
ms (1K x 16) and 0.8 ms (1K x 64) and in the server logs read no request ever arrived inside one; clients need 4-8 ms
(D-126), so the likely reason is that replacements arrive after the hold ends. A fault in receiving or counting arrivals was not
ruled out (the patch's unit tests use a stand-in queue). Gate as the lead: probes 8/8, 4/8 identical, 4 near-ties. Measurement: GPU idle between the drafter's end and the target's forward
launch, taken at the launch, i.e. after input preparation, is 0.057 ms per decode step at 1K x 4 and 0.29 ms at 1K x 64 (`-ls0`): D-138's reading that the GPU is
almost never idle holds at 1K x 4, although its start event was recorded before input preparation and could have hidden more. First `-ls` /
`-ls0` configs (on dkv8a) lacked the patch in `image_patches`; never run, removed.

**D-145 (2026-11-24) v2 lead vs v1 (gemma4-inference) on Backboard's heatmap seeds; audit of their numbers.** The owner
supplied a heatmap (said to have been in Backboard's post and removed; not confirmed) of Backboard over "Magni", i.e. our v1 (`best-e8-pfa2-sync-hybtok` assumed; which config they ran is not established), with a
"Before" table (seeds 0-9) and a "Now" table (seeds 0, 1, 5, 6). Same-GPU pairs v1 (A) vs `…-dkv8a-lmhq` (B), seeds 0, 1, 5,
6, one repeat each, **all AB (v1 first; not counterbalanced)**; means over seeds. Speed-up over v1, ours (Now / Before):

| | throughput | mean TTFT | p90 TTFT |
|---|---|---|---|
| 1K x 1 | 1.398 (1.46 / 1.29) | 1.004 (1.04 / 1.03) | 1.028 (1.06 / 1.06) |
| 1K x 4 | 1.221 (1.29 / 1.14) | 0.919 (1.22 / 1.21) | 0.836 (1.05 / 1.27) |
| 1K x 16 | 1.177 (1.19 / 1.12) | 1.044 (1.29 / 1.30) | 0.995 (1.21 / 1.08) |
| 1K x 64 | 1.047 (1.11 / 1.08) | 1.037 (1.13 / 1.11) | 1.147 (1.17 / 1.20) |
| 8K x 1 | 1.347 (1.44 / 1.27) | 1.055 (1.07 / 1.06) | 1.050 (1.07 / 1.06) |
| 8K x 4 | 1.156 (1.19 / 1.13) | 0.994 (1.08 / 1.08) | 0.813 (1.13 / 1.17) |
| 8K x 16 | 1.114 (1.13 / 1.09) | 1.018 (1.11 / 1.10) | 0.842 (1.17 / 1.12) |
| 8K x 64 | 1.069 (1.06 / 1.05) | 1.089 (1.12 / 1.10) | 1.345 (1.33 / 1.16) |

Behind "Now" on throughput at 7 of 8 by 1-7 % (1K x 16 and 8K x 16 within 1.5 %, unsettled without counterbalancing), ahead at 8K x 64 by
0.8 %; ahead of "Before" except 1K x 64. After the first burst: 1K x 4 median TTFT 95 (v1) -> 106 ms (v2), a uniform shift with mean engine step 24.5 -> 30.0 ms; 8K x 4 554 -> 548,
8K x 16 574 -> 552 ms, p90 within 2 %: the 8K whole-run p90 losses are the first burst and collisions. Audit: the 2026-11-09 article states seed 0 and one run per
point (8K x 4: seeds 0-2 averaged); the 2026-11-18 article states seeds only for the original evaluation, so its own seeds are an inference. The saved 2026-11-18 20:21 UTC text capture equals today's page apart from
table formatting; it has no images, so it neither confirms nor rules out the heatmap. p90 TTFT at >= 4 requests varies 10-20 % between identical runs (CV), so single-run p90 comparisons settle little.

**D-146 (2026-11-24) Where the 4-8 ms between a last token and the next arrival go; host-latency patches; nothing adopted.**
Patches `latency_trace` / `latency_trace_fe` (env `G4_LATENCY_TRACE`, measurement only) stamp one finish -> next-arrival cycle
in both server processes; `kernels/trace_arrivals.py` reads them. Lead (`…-dkv8a-lmhq-lt`, one run with the unchanged client, seed 0; 28 matched pairs at 1K x 4, 128 at 1K x 16; matched in finish order), ms median / p90:

| hop | 1K x 4 | 1K x 16 |
|---|---|---|
| core: outputs queued -> output thread has them | 0.45 / 0.66 | 0.87 / 1.18 |
| core msgpack + zmq send | 0.07 / 0.29 | 0.08 / 0.28 |
| zmq -> frontend, decode, output handler | 0.26 / 0.33 | 0.28 / 0.35 |
| frontend: process_outputs, finish chunk, usage / [DONE] / end | 0.64 / 0.69 | 0.96 / 1.86 |
| **server out, total** | **1.42 / 1.66** | **2.25 / 3.06** |
| **client + loopback: end of body -> first request bytes** | **2.30 / 2.44** | **2.58 / 3.25** |
| API server: body, routing, parse, validate | 0.72 / 0.77 | 0.68 / 0.77 |
| tokenize (render) | 1.53 / 1.71 | 1.44 / 2.25 |
| SamplingParams, response start (access log), add_request, zmq send | 0.92 / 1.00 | 0.83 / 1.02 |
| zmq -> core, decode, preprocess, input queue | 0.37 / 0.42 | 0.37 / 0.47 |
| **server in, total** | **3.50 / 3.81** | **3.29 / 4.34** |
| **outputs queued -> next request in the core's input queue** | **7.23 / 7.74** | **8.14 / 10.54** |

Component medians do not add exactly to total medians. About 70 % of the 1K x 4 total is the server's; the client part includes loopback TCP
and uvicorn's accept, not separated. GC is ruled out (no pause over 0.6 ms in the window at 1K x 4). The window: the drafter ends on the
GPU 7.6 ms (1K x 4, p90 7.7) / 6.1 ms (1K x 16) after the outputs; host prep of a step that admits a prompt takes 0.34 + 2.1 ms (schedule
+ forward launch), so an arrival costs no GPU idle up to about 5.1 ms at 1K x 4 and 3.3 ms at 1K x 16. The 1K x 4 distribution (p5 6.2, p95 7.7) is entirely beyond it.

Tokenizer: the 0.06 ms of `hybrid_tok_probe` came from repeated prompts. Unseen text (`kernels/tok_fresh_probe.py`) costs fastokens 0.65 ms (hot) /
0.8-1.0 ms (after 30 ms idle) at 1K and 2.8-5.2 ms at 8K (HF: 1.4 / 1.5-3.2 and 13-19 ms). In serving the call is 1.2-1.4 ms.

Changes, each env-gated, off by default, output-neutral: `core_inline_send` (busy loop sends outputs when the output thread is idle), `render_inline` (prompts up to N characters
tokenized on the event loop), `output_spin` (spinning wait for the sampled tokens), `route_first`, `--disable-uvicorn-access-log` (`…-fe`), and `frontend_spin` (event loop polls while serving; not in `…-fe`).
Traced at 1K x 4, each run on a different GPU: lead 7.23 -> inline send + render_inline + frontend_spin 6.42 -> `…-fe-ls` 5.92 (server out 1.00, server in 2.68) -> plus
frontend_spin 5.78 ms median (p90 7.7 / 7.8 / 6.9 / 7.2). Most useful: inline send (0.45 -> 0.08 ms at 1K x 4, 0.87 -> 0.08 at 1K x 16; host prep of decode steps 1.69 -> 1.45) and the access log (0.35 -> 0.03 ms
response start). frontend_spin: 0.1 ms, one core, rejected. (The first `…-fe-lt` run, config hash `ea3da4b2`, had frontend_spin and the access log; the config was renamed in content afterwards.)

late_sched is verified: `tests/test_late_sched_engine.py` (GPU image, vLLM's own input thread over ZMQ, `add_request`, `Scheduler.add_request` and a CUDA event behind real GPU work; 3 passed): a request sent in a
hold is received, scheduled and counted, two in one hold too, one after it stays queued. D-144's "no request arrived inside a hold" was therefore correct. New knobs `G4_LATE_SCHED_POLL_US` / `_BACKOFF_MS` (defaults unchanged); with 50 us and 0.1 ms the holds
last 5.3-5.6 ms (3.5 in D-144) with 0.13 ms GPU idle per decode step.

Pairs vs `…-dkv8a-lmhq` (same GPU, AB + BA, seed 0, n = 2), gate as the lead (probes 8/8, 4/8 identical, 4 near-ties; B's tokens equal A's on 8/8 prompts, both passes, in every pair):

| pair | trial | tok/s A -> B (B/A) | mean TTFT | median | p90 |
|---|---|---|---|---|---|
| `-fe` 1K x 4 | AB | 1005.5 -> 1005.7 (1.000) | 121.0 -> 114.4 (0.946) | 105.1 -> 104.8 (0.997) | 165.9 -> 109.5 (0.660) |
|  | BA | 1016.5 -> 1022.2 (1.006) | 116.4 -> 120.0 (1.031) | 104.6 -> 104.3 (0.998) | 152.8 -> 162.5 (1.063) |
| `-fe-ls` 1K x 4 | AB | 1004.9 -> 1010.4 (1.005) | 116.4 -> 114.8 (0.986) | 105.9 -> 107.1 (1.012) | 117.6 -> 118.3 (1.006) |
|  | BA | 1024.6 -> 1014.3 (0.990) | 118.7 -> 115.5 (0.973) | 105.8 -> 106.3 (1.005) | 163.0 -> 115.5 (0.709) |
| `-fe` 1K x 16 | AB | 2609.5 -> 2631.6 (1.008) | 173.2 -> 170.9 (0.986) | 114.2 -> 113.8 (0.996) | 223.9 -> 221.4 (0.989) |
|  | BA | 2649.7 -> 2642.1 (0.997) | 173.9 -> 175.1 (1.007) | 114.3 -> 114.1 (0.998) | 220.5 -> 204.4 (0.927) |
| `-fe` 1K x 1 | AB | 326.8 -> 330.7 (1.012) | 70.1 -> 71.4 (1.019) | 69.8 -> 70.2 (1.007) | 76.2 -> 77.1 (1.011) |
|  | BA | 330.5 -> 330.6 (1.000) | 73.0 -> 72.2 (0.989) | 72.2 -> 72.3 (1.002) | 79.6 -> 77.0 (0.968) |

Ties everywhere (the p90 ratios are the usual swing). Without late_sched a faster host cannot help at 4 or 16 requests: arrivals still miss the frozen batch. With it, 10 of 28 (traced, `-fe-ls`), 7 of 28
(with frontend_spin) and 2 and 4 of about 36 (untraced pair, two trials) arrivals joined the next batch; a hold cannot be longer without idling the GPU every step. 1K x 1 shows no TTFT gain from 1 ms less server time (noise about +-2 %), which is unexplained. Nothing adopted.
Not enough remains: a typical arrival is still 0.5-1 ms late, and the rest is the client (about 2.0-2.3 ms), new-text tokenization, and ordinary FastAPI / msgpack / asyncio work in cold caches. At 8K (D-126: 8-16 ms) it is out of reach.
Not tried: splitting a prefill from the decode step it joins (a mixed 1K step takes 71-76 ms against an estimated 50-55 ms for the prefill alone; inferred from 1K x 1, costs throughput), a C++ / Rust front end, pairing at 8K or 1K x 64, `-fe-ls` at 1K x 16 (its window is 3.3 ms against p5 5.7).
One probe launch was cut off by a shell timeout (`tok_fresh_probe`, 06:55 UTC); its app was stopped and the run repeated.

**D-147 (2026-11-24) An admitted prompt in its own step (`split_prefill`): TTFT for throughput, not adopted.** Scheduler patch
(`G4_SPLIT_PREFILL` = largest running + waiting load): when a request waits and others decode, the decodes skip one step so the
prompt runs alone; never two such steps in a row. Config `…-lmhq-sp` (16) vs `…-lmhq`, same GPU, gate as the lead (probes 8/8,
4/8 identical, 4 near-ties). B/A (throughput; mean / median / p90 TTFT): 1K x 4 seed 0 AB 0.998; 0.981 / 0.946 / 1.401, seed 1
AB 0.974; 0.891 / 0.938 / 0.665, seed 0 BA 0.986; 0.930 / 0.947 / 0.988 (the fourth pair did not fit the job); 1K x 16 seed 0
BA 0.966; 0.917 / 0.883 / 0.897, AB 0.969; 0.926 / 0.880 / 0.760. Median TTFT falls about 6 % at 1K x 4 and 12 % at 1K x 16 in
every pair, throughput falls in every pair. Acceptance is unchanged, so the cost is the extra step. Kept as a variant, off by default.

**D-148 (2026-11-24) Confidence-ranked verification above 32 requests (`adaptive_verify`): wins at 64 requests, loses at 16; variant `…-lmhq-av7`, not adopted here.** Headroom first
(`…-lmhq-avm`, 1K seed 0, uniform chains K = 8 at 64 and 12 at 16, raw trace `G4_SPEC_STATS_TRACE`, `kernels/adaptive_sim.py`): 1077 full steps x 64 requests, 1302 x 16. The draft's rank-1 probability
(softmax over its 32 rescored candidates) ranks well: 71 % of reached depths have p >= 0.999 (accepted 99.7 %), p in 0.5-0.9 is over-confident by up to 22 points (0.8-0.9 -> 63 %), AUC of cumprod p for "depth 4 / 8 accepted"
0.94 / 0.95; per-depth recalibration adds <= 0.3 %. Simulated tokens per step at 64 (uniform 4 = 3.96): best 4R of K = 6 4.44 (1.12x), 4.5R of K = 7 4.83 (1.22x); oracle 4.64 / 5.05. With 1.4 ms per draft pass (measured) and
0.07-0.09 ms per verify row (inferred from earlier depth pairs) that is an estimated +4 to +6 %, flat around K = 6-7, 4-4.5R. At 16: 8R of K = 12 1.04x the tokens of uniform 10 with 32 fewer rows.

Patch (env `G4_ADAPT_VERIFY=lo:hi:K:drafts per request`, unset = upstream): vLLM 0.33 already has the device-side path (trimmed query_start_loc / cu_num_logits; input ids, positions, rejection, KV accounting follow; the scheduler counts
rejected = scheduled - accepted); the patch supplies a fixed-budget manager ranking on the draft head's stats buffers, one FULL graph per (R, R + budget, q <= K + 1) beside the uniform ones (the tva chain kernel reads row counts on the device),
and runs draft pass 0 on the last accepted row of each request. Trees, 5-15 and 17-32 requests untouched; mixed prefill steps are trimmed too. Torch tests in the engine image: 28 passed (with spec_stats). First measured step time (`…-av6-st`, K = 6, 4R): decode GPU span 50.3 ms at 64 requests
(lead 49.9 in D-138, before the FP8 draft KV), draft 7.8 ms, 4.56 tokens per step.

Pairs vs `…-dkv8a-lmhq` (same GPU; tokens per step A -> B):

| pair | trial | B/A tok/s | tokens/step | mean TTFT ms |
|---|---|---|---|---|
| `av6` (K 6, 4R) 1K x 64 s0 | AB | 1.026 | 4.21 -> 4.58 | 402 -> 387 |
|  | BA | 1.027 | 4.21 -> 4.57 | 399 -> 393 |
| `av7` (K 7, 4.5R) 1K x 64 s0 | AB | 1.027 | 4.21 -> 4.93 | 418 -> 402 |
|  | BA | 1.046 (A low: 4046) | 4.20 -> 4.93 | 410 -> 399 |
| `av716` (K 7, 4.5R) 1K x 64 s1 | BA | 1.032 | 4.18 -> 4.89 | 417 -> 403 |
|  | AB | 1.029 | 4.17 -> 4.91 | 411 -> 400 |
| `av716` (K 12, 8R) 1K x 16 s1 | BA | 0.969 | 6.38 -> 6.33 | 181 -> 177 |
|  | AB | 0.983 | 6.39 -> 6.39 | 174 -> 177 |
| `av7` 8K x 64 s0 | AB | 1.013 | 4.09 -> 4.83 | 2483 -> 2514 |
|  | BA | 1.014 | 4.09 -> 4.84 | 2531 -> 2519 |
| `av7` 8K x 64 s1 | BA | 1.016 | 4.05 -> 4.82 | 2491 -> 2508 |
|  | AB | 1.014 | 4.07 -> 4.81 | 2493 -> 2479 |

1K x 64: 6 of 6 trials 1.026-1.046 (av7: 1.027 / 1.046 / 1.032 / 1.029); 8K x 64: 4 of 4 trials 1.013-1.016. 16 requests rejected: the simulated token gain did not appear (next steps start where the last one was cut, at the uncertain tokens, while a fixed
depth keeps restarting inside easy runs: the simulation undershot the uniform baseline by 3 % there (6.17 vs 6.38) and by 6 % at 64 (3.96 vs 4.20) but the ranked policies by only 1-3 %). The same effect takes the 64-request estimate from +5 to the measured +3 %.
Gate per pair: probes 8/8, 4/8 identical, 4 near-ties <= 0.25 nats, as the lead; it runs at 1 request (trees), so it does not touch trimmed steps. Evidence for those: generated texts at 64 requests, identical-text counts of 640 per workload, lead vs lead / lead vs variant:
1K s0 165, 173 / 145-170 (av6, av7), 1K s1 199 / 157-177, 8K s0 187 / 152-171, 8K s1 153 / 137-149, so the variant agrees with the lead on about 5-20 % fewer whole texts than the lead with its own repeat (variant repeats agree as often as lead repeats, 138-176; batch composition changes with step timing, inferred, not isolated). This is not token-level proof.
Limits: n = 2 per seed and order, two seeds; structured outputs, logprobs and sampling (temperature > 0) with trimmed steps untested at runtime (layout covered by unit tests only); batches above 96-102 requests fall back to piecewise graphs (no varlen capture); 17-63 requests and other workloads not paired; K = 7 charges
512 tokens per step against the 8704 budget, which leaves exactly 8192 for a prompt. Not tried: a budget that adapts per step (only a fixed one per request), K = 8 with 5R, ranking on a second feature, dropping requests from late draft passes, 33-63 requests with their own rule.

**D-149 (2026-11-24) Draft depth chosen from recent acceptance (`tree_adapt`, `G4_TREE_DEPTHS`).** At 1-4 requests 33-35 % of the tree
steps accept all 12 drafted levels and 28-37 % at most 3 (last server logs of 1K / 8K x 1 / 4). A budget can now have its own draft
depth (the draft graphs are captured per budget); the scheduler maps the table's budget to a shallow / deep one by an exponential
average of the accepted counts (host values, no sync; the choice made while scheduling a step applies to the drafts proposed after it,
so it rests on acceptance one verify earlier). Which drafts are proposed changes, outputs do not.
Fixed depth at 1K x 1 vs `…-lmhq` (seed 0): 16 1.022 (BA) / 1.039 (AB), 20 1.022 (AB) / 1.005 (BA); acceptance 8.99 -> 10.14 -> 10.38,
about 0.45 ms per pass of a 23 ms step (from decode time / steps). Logged acceptance (depth 20, n = 2554 steps): autocorrelation 0.63 / 0.53 /
0.44 at lags 1 / 2 / 3; a simulated rule gave 1.148 but the same simulation gave 1.050 / 1.072 for fixed 16 / 20 (measured means 1.030 / 1.013).
`…-ta1` (depth 8 / 12 / 20 for budgets 62 / 63 / 64; average 0.4, <= 4 -> 8, >= 8 -> 20): 1K x 1 1.108 (AB) / 1.094 (BA), 8K x 1 1.044 (BA)
/ 1.055 (AB), seed 0, acceptance 9.91-10.10; gate 8/8 probes, divergences near-ties only (identical prompts 3/8 at the first and 4/8 at the
second; `-d16` 2/8, lead 4/8). The first `-d16` run failed at capture (parent lookup sized for the shallow budget, fixed in 6498b47b).
Not adopted yet: 2-4 requests, a deeper top level and other seeds follow.
Later the same day (`…-lmhq`, same GPU, seed 0): `-ta2` adds the rule at 2-4 requests (44 / 45 / 46 and 24 / 25 / 26, depth 8 / 12 / 18-20): 8K x 4 1.053
(BA) / 1.029 (AB). `-ta3` (28 levels at the top, 1 request): 1K x 1 1.103 (BA) / 1.124 (AB) but mean TTFT 1.051 / 1.039 - inferred: the useless
deep draft of a finished request still runs when the next prompt arrives. `G4_TREE_ADAPT_TAIL=8` uses the shallow budget when a request has at
most 8 tokens left. `-ta4` (8 / 12 / 20 / 28 by average <= 4 / >= 8 / >= 13, tail): 1K x 1 1.120 (AB; the second pair did not fit the job) with
TTFT 0.987, 8K x 1 1.056 / 1.043 with TTFT 1.00, 1K x 4 1.000 / 1.005 (a tie: tokens per step +5.6 %, step time +3.5 %; median TTFT 1.042-1.051).
Gate: near-ties only everywhere, 3 to 5 of 8 prompts identical.
`-ta5` (3-4 requests: 16 deep from an average of 9.5, 8 up to 5): 1K x 4 1.031 (AB) / 1.043 (BA), mean TTFT 1.018 / 0.999, p90 1.24 / 1.14 (worse in both,
inside the known swing but not settled); 8K x 4 1.018 / 1.007. `-ta6` (from 4096 tokens of context: 18 deep from 8): 8K x 4 1.035 (BA) / 1.040 (AB),
mean TTFT 1.026 / 1.009, p90 1.62 / 1.00. Gate: near-ties only, 4 to 5 of 8 prompts identical. Not adopted yet: direct pairs vs v1 and other seeds follow.

**D-150 (2026-11-24) `-ta6` vs v1 on seeds 0, 1, 5, 6 (the heatmap's "Now" seeds).** Same-GPU pairs v1 (A) vs `…-lmhq-ta6` (B), one repeat per seed,
two seeds AB and two BA per workload; geometric means of B/A over seeds (min-max). Speed-up over v1, heatmap convention (TTFT = A/B):

| | throughput | "Now" | mean TTFT | "Now" | p90 TTFT |
|---|---|---|---|---|---|
| 1K x 1 | 1.563 (1.519-1.588) | 1.46 | 1.004 | 1.04 | 1.023 |
| 8K x 1 | 1.432 (1.424-1.438) | 1.44 | 1.057 | 1.07 | 1.054 |
| 1K x 4 | 1.272 (1.249-1.309) | 1.29 | 0.929 | 1.22 | 1.013 |
| 8K x 4 | 1.197 (1.176-1.212) | 1.19 | 0.980 | 1.08 | 0.699 |

Throughput: ahead at 1K x 1; 8K x 4 (+0.6 %) and 8K x 1 (-0.6 %) are level within the seed spread; 1K x 4 is 1.4 % behind. Mean TTFT is behind "Now"
at all four. The 8K x 4 p90 is worse than v1 in all four seeds (1.04, 1.56, 1.57, 1.64): 976-1026 vs 608-652 ms in three of them, so it is not
run-to-run noise; per-request TTFTs (seeds 0 and 1): outside the first burst 4 and 3 requests at 935-1087 ms (prompts that arrive while another one is
prefilled), none for v1, and with 40 requests the p90 rank sits right there. 1K x 4 p90 is mixed
(0.75-1.23). Median TTFT at 1K x 4 is 106-107 vs 93-96 ms. Gate: 8/8 probes, near-ties only, 4 to 5 of 8 prompts identical.
`-ta7` (40 levels at 1 request from an average of 18) vs `-ta6`, seeds 2 and 3 (not heatmap seeds), throughput: 8K x 1 0.982 / 0.993 (AB), 0.982 / 0.991 (BA);
1K x 1 0.981 / 0.986 (BA), 0.997 (AB; the last pair did not fit the job). Acceptance is nearly unchanged (`-ta7` vs `-ta6`: 1K x 1 10.01 vs 9.97 and 10.91 vs 10.76,
8K x 1 9.49 vs 9.57 and 9.80 vs 9.65), so the extra levels cost
draft time without adding tokens. Rejected: 28 is deep enough.
Tests for the D-149 code (2026-11-24): selftest 407 passed, 190 skipped (before the capture fix below); engine tests in the vLLM image (draft_kv_fp8, tree_adapt,
tree_spec, verify_head) first 131 passed, 2 failed: 23abc1f6 captured every listed budget's draft graph even with `G4_TREE_ADAPT` unset. Now gated on
`G4_TREE_ADAPT` like the target graphs: 133 passed, 1 skipped (needs `G4_VLLM_SRC`). The `-ta` configs set it, so their captures do not change.

**D-151 (2026-11-24) Batched greedy gate; `-ta6av7` (D-148 + D-149 in one config).** `g4bench modal job --batched-gate N:CONC` sends N distinct prompts (short, ~1K, ~2K)
at CONC concurrent requests (ids only, EOS ignored, 256 tokens) and re-scores every generated token alone on the same server with `prompt_logprobs`; a token
passes as argmax or within 0.25 nats. 128 prompts at 64, 32768 tokens each: `-ta6av7` 32706 argmax, 61 near-tie, 1 not (gap 0.3125); `…-lmhq` 32710, 54,
4 not (0.27, 0.375, 0.375, 3.125). No evidence that trimmed steps add errors. The 3.125 gap (prompt b047, position 181, a "1" where the re-score prefers "0") is
not a near tie and is in the lead; cause open. Identical texts between the two: 56 of 128.
Follow-up on the 3.125 gap (out-of-tolerance tokens, 64 concurrent requests): 384 prompts (98304 tokens): `…-lmhq` 16 (max 3.125), `vllm-0.33.0-mtp4` (article
recipe) 43 (max 7.625), `…-dkv8a` (no `verify_head`) 5 (max 0.625). 768 prompts (196608 tokens): `…-lmhq` 22 (max 3.625), `…-dkv8a` 17 (max 3.125). With the larger set the
two are close (22 vs 17; the 384-prompt gap did not repeat) and both are below the article recipe's rate, so the misses are not specific to our patches or to `verify_head`. Cause not isolated;
the re-score path's own numerics are not separated from the decode path's, and the misses were not traced to a step.
`-ta6av7` gate, 768 prompts (196608 tokens): 18 not (max 1.625; one gap >= 1) vs `…-lmhq` 22, `…-dkv8a` 17: no sign of extra errors from trimmed steps.
`-ta6av7` vs v1 at 1K x 64, seeds 0, 1 (AB) and 5, 6 (BA), throughput: 1.079 / 1.079 / 1.078 / 1.077 (geometric mean 1.078, "Now" 1.11); mean TTFT
0.966 / 0.945 / 0.954 / 0.959 of v1, median 1.00 / 0.975 / 1.00 / 1.00, p90 0.738 / 0.954 / 0.905 / 0.991.
`-ta6av7` vs v1 on the other heatmap points measured so far, seeds 0, 1, 5, 6, one repeat per seed, two seeds per order (8K x 64 and 8K x 16: 0, 1 BA, 5, 6 AB; 1K x 16: 0, 1 AB, 5, 6 BA).
Throughput per seed, geometric mean, "Now"; then TTFT ratios (B/A, below 1 is better), geometric means:

| | throughput (seeds 0, 1, 5, 6) | mean | "Now" | mean / median / p90 TTFT |
|---|---|---|---|---|
| 8K x 64 | 1.081 / 1.085 / 1.084 / 1.086 | 1.084 | 1.06 | 0.942 / 0.782 / 0.853 |
| 1K x 16 | 1.163 / 1.198 / 1.178 / 1.184 | 1.181 | 1.19 | 0.971 / 1.039 / 1.140 |
| 8K x 16 | 1.104 / 1.099 / 1.112 / 1.106 | 1.105 | 1.13 | 0.948 / 0.955 / 0.830 |

Ahead at 8K x 64, 0.8 % behind at 1K x 16 (inside the seed spread) and 2.2 % behind at 8K x 16; every seed there is below "Now", so the earlier 1.114 (lead, all AB) was optimistic. The
mean-TTFT speed-ups (1.062, 1.030, 1.055) trail "Now" (1.12, 1.29, 1.11) at all three. 1K x 16 p90 is 14 % worse than v1 on average (0.99 to 1.27 by seed); 8K x 16 p90 is level on seeds 0, 1
(1.02, 1.03) and 0.64-0.71 on 5, 6. The 16-request steps use neither adaptive depth nor adaptive verification, so this also re-measures the lead there.

**D-152 (2026-11-24) Batch-global node budget for the dynamic trees at 3-4 requests: not enough headroom, not built.** Idea: share the step's tree rows between requests by path
probability instead of 25 nodes each. Measurement without building it (`tree_trace`, env `G4_TREE_TRACE`, configs `…-ta6av7-gtem` / `-gtgm`): 56-59 node trees are verified, and the accepted
path is cut to what 24-27 nodes per request (equal), or the best sum of those across the batch (global), would have accepted, so each run's steps start where its policy would start;
draft passes are unchanged (the pool holds 116-276 candidates per request). Two servers per policy, seeds 2, 3 and then 4, 7, 8 (equal first, then global first), 40 prompts each, greedy; tokens per request-step over the whole point:

| | seed 2 | 3 | 4 | 7 | 8 | mean |
|---|---|---|---|---|---|---|
| 1K x 4 equal -> global | 8.284 -> 8.412 | 8.346 -> 8.365 | 8.192 -> 8.319 | 7.950 -> 7.999 | 8.043 -> 8.175 | |
| ratio | 1.015 | 1.002 | 1.015 | 1.006 | 1.016 | 1.011 (sd 0.7 %) |
| 8K x 4 equal -> global | 7.179 -> 7.365 | 8.445 -> 8.512 | 8.213 -> 8.471 | 7.874 -> 7.898 | 7.239 -> 7.790 | |
| ratio | 1.026 | 1.008 | 1.031 | 1.003 | 1.076 | 1.029 (sd 2.9 %) |

The 8K spread is not policy: the runs diverge to different texts (5-14 of 40 identical; in seed 8 the accepted length of the full 56-59 node tree is 7.51 vs 8.06, which no node allocation
changes). The same steps re-scored under both budgets (20 workload-runs, about 1100 four-request steps each) give global / equal 1.002-1.012 (mean 1.006, standard error about 0.15 % each). The ceiling is low too: an oracle that
knows the accepted paths reaches 1.04-1.05 at the same rows, and all 56-59 nodes 1.05-1.06. With 12 nodes per request the global budget would gain 2-6 %, but 25 is what serves. Stop rule
(3 % tokens per step at 4 requests) not met: 1K x 4 is 1.1 %, 8K x 4 2.9 % with the confounded seed 8 and 1.7 % without it; re-scored both are below 1 %. A build would also need per-request tree sizes up to 59, varlen
graphs and device-side topology. Verified: torch tests of the trace (77 passed, 1 skipped with tree_spec's in the engine image), probes 8/8 in all four runs, on-policy totals above. Not measured: 2-request steps (45 nodes each), and
throughput of any build. The runs used seeds 2, 3, 4, 7, 8 only; timings of these runs mean nothing (one device sync per step).
Measurement code stays on branch `perf/global-tree` (3deb7279), not merged.

**D-153 (2026-11-25) Deeper drafts above 32 requests (`-ta6av8`: K = 8, 5 verified per request, token budget 8768): rejected.** `-ta6av7` (A) vs `-ta6av8` (B) at 1K x 64, seeds 2 and 3 (not heatmap seeds),
n = 1 per seed and order: throughput 1.003 / 1.014 (AB), 1.009 / 1.011 (BA), geometric mean 1.009; tokens per step 4.82-4.91 -> 5.11-5.17; mean TTFT 1.024 / 1.018 / 1.028 / 1.022 (worse in
all four), median 1.029-1.041, p90 0.90-1.17. Throughput gains 0.9 % and TTFT loses 2.3 %: the longer step delays arrivals, and TTFT is the larger gap. 8K x 64 not run. The 64-request throughput gap stays at about 3 %.
Tests (2026-11-25): selftest 417 passed, 195 skipped, 1 failed (stale argument namespace in `tests/test_greedy_gate.py` without `batched_gate`; fixed in a58b47b9 and the test run directly passes, full rerun pending);
engine tests (adaptive_verify, tree_adapt, tree_spec, verify_head, draft_kv_fp8) 118 passed, 1 skipped (needs `G4_VLLM_SRC`).

**D-154 (2026-11-25) `-ta6av7` vs v1 at 1 and 4 requests, seeds 0, 1, 5, 6, the opposite order per seed to D-150.** One repeat per seed; D-150's `-ta6` pairs plus these make each seed measured in both orders.
Throughput over v1 (`-ta6av7` / `-ta6` of D-150 / "Now"): 1K x 1 1.558 / 1.563 / 1.46; 8K x 1 1.413 / 1.432 / 1.44; 1K x 4 1.261 / 1.272 / 1.29; 8K x 4 1.196 / 1.197 / 1.19. Mean TTFT speed-up (same order): 0.994 / 1.004 / 1.04;
1.050 / 1.057 / 1.07; 0.896 / 0.929 / 1.22; 1.039 / 0.980 / 1.08. At 8K x 1 acceptance is lower in all four seeds (9.76, 8.44, 9.93, 9.77 vs 10.17, 8.83, 9.97, 10.04) and all four ratios are 0.2-2.7 % lower: not explained (different GPU and texts, or the
adaptive_verify patch costing something outside its range); a direct `-ta6` vs `-ta6av7` pair follows.
8K x 4 p90: correction to D-150, which called our p90 loss real. Absolute p90 over all 8 seed-runs per side: `-ta6`/`-ta6av7` 976, 1006, 632, 1026, 1034, 653, 585, 590 ms; v1 626, 613, 608, 652, 673, 655, 1025, 1084 ms. The metric is bimodal (about 600 or about 1030, as the count of
delayed prompts among 40 straddles the p90 rank) and v1 is in the high mode in 2 of 8, ours in 4 of 8: no reliable difference in 8 runs per side. 1K x 4: median 107 vs 93-96 ms in all 8 pairs, p90 112-165 vs 99-158, so there the slower arrival is real.

**D-155 (2026-11-25) `-ta6` vs `-ta6av7` directly (one server each, same GPU): no cost at 8K x 1, 1K x 4 open.** Seeds 0 and 1, B/A throughput: 8K x 1 1.012 / 1.001 (AB), 1.000 (BA; the seed 1 BA pair is invalid (no ratios)), accepted length identical
(9.76 / 8.44), so nothing outside the 33+ range changed there. 1K x 4: seed 0 1.020 (BA) / 0.985 (AB), seed 1 0.969 (BA) / 0.960 (AB), geometric mean 0.983, accepted length 8.14-8.23 (A) vs 8.02-8.19 (B); TTFT mean 1.02, 1.015, 1.00, 0.97. The patch only
acts above 32 requests, so a loss at 4 would come from its per-step host path or be spread: four ratios from 0.960 to 1.020 do not settle it, seeds 2 and 3 follow. `-ta6` itself accepts 9.76 / 8.44 here against 10.17 / 8.83 in D-150 (same seeds; same GPU type but another
host, and the code changed in between): not explained, and it means the 8K x 1 drop in D-154 is not from `-av7`.
Selftest on 4c165571: 418 passed, 195 skipped (the `batched_gate` fixture fix included).

**D-156 (2026-11-25) `-ta6av7` adopted as the lead.** `-ta6` vs `-ta6av7` at 1K x 4, seeds 2 and 3 (n = 1 per seed and order): 1.039 / 1.019 (AB), 1.010 / 0.981 (BA). With D-155's 1.020 / 0.985 / 0.969 / 0.960, the eight ratios have geometric mean
0.997 (spread about +-3 %), so no cost at 4 requests shows; 8K x 1 was 1.000-1.012 (D-155). Gains over the previous lead are +2.6 to +4.6 % at 1K x 64 and +1.3 to +1.6 % at 8K x 64 (D-148). Evidence for adoption: greedy gate and probes in every pair, batched gate (768 prompts
at 64) not worse than the lead (D-151), engine tests 118 passed, selftest 418 passed. Not established: 1K x 1, 8K x 4 and the 16-request workloads were compared only with v1, and structured output, logprobs and temperature > 0 on trimmed steps are untested.
Absolute throughput from the v1 pairs (mean of seeds 0, 1, 5, 6) over Backboard's published 2026-11-18 figures: 1K x 1 1.165, 1K x 4 1.045, 1K x 16 1.001, 1K x 64 0.997, 8K x 1 1.048, 8K x 4 1.036, 8K x 16 0.994, 8K x 64 1.033. These are not
calibrated: our GPUs run the article's recipe 1-3 % faster than the article did, so a same-GPU ratio to `mtp4` is needed (next). Mean p90 TTFT over the same figures (Backboard / ours would be below 1): ours is higher at every workload, 77 vs 71 ms at 1K x 1 to 151 vs 80 ms at 1K x 4.

**D-157 (2026-11-25) Final confirmation: article recipe `mtp4` (A) vs lead `-ta6av7` (B) at all eight workloads.** Seed 0, n = 2 per workload (one AB, one BA), eight GPU containers; all 16 pairs valid, probes 8/8 in all 16 runs, 58 of 58 greedy
divergences near-ties. B/A geometric mean; calibrated = B/A x the article's published vLLM figure; uncalibrated = our absolute tok/s (mean of 2); p90 TTFT absolute ms:

| | B/A | mtp4 / article vLLM | calibrated / Backboard | uncalibrated / Backboard | p90 ours / Backboard (ms) |
|---|---|---|---|---|---|
| 1K x 1 | 1.926 | 1.010 | 1.145 | 1.157 | 80 / 70.6 |
| 1K x 4 | 1.602 | 1.001 | 1.073 | 1.074 | 171 / 80.4 |
| 1K x 16 | 1.401 | 1.018 | 0.989 | 1.007 | 197 / 169.3 |
| 1K x 64 | 1.156 | 1.016 | 0.989 | 1.005 | 383 / 367.5 |
| 8K x 1 | 1.727 | 1.013 | 1.042 | 1.056 | 514 / 501.7 |
| 8K x 4 | 1.584 | 1.022 | 1.017 | 1.040 | 1007 / 565.8 |
| 8K x 16 | 1.411 | 1.021 | 0.985 | 1.006 | 1114 / 1040.0 |
| 8K x 64 | 1.256 | 1.005 | 1.016 | 1.021 | 2954 / 2040.3 |

Geometric mean 1.031 calibrated, 1.045 uncalibrated. Uncalibrated is above 1 at all eight, but our GPUs run the article's recipe 0.1-2.2 % faster than the article did, and it is seed 0 only (the 4-seed v1 pairs of D-156 gave 0.997 at 1K x 64 and 0.994 at 8K x 16),
so it is not a win at every workload: 1K x 16, 1K x 64 and 8K x 16 are 1.1-1.5 % behind when calibrated, about the size of the run-to-run noise. The article's 8K x 4 is the mean of seeds 0, 1, 2; ours is seed 0. TTFT p90 is above theirs at every workload
(8K x 64 2954 vs 2040 ms, 1K x 4 171 vs 80, 8K x 4 1007 vs 566, the last one bimodal, D-154); against `mtp4` the mean TTFT is 0.70-0.89x.

**D-158 (2026-11-25) Mixed batched gate (`--batched-gate N:CONC:mixed`): greedy, logprobs, JSON schema and temperature 0.8 together at 64 requests.** `-ta6av7` vs the article recipe `mtp4`, 512 requests each (128 per kind, 256 tokens; JSON up to 512),
outputs re-scored alone. No request or re-score errors, no wrong lengths, no missing logprobs in either. Tokens beyond a near tie (0.25 nats): greedy 5 vs 24 of 32768, logprobs 3 vs 12; returned vs re-scored logprob, mean absolute difference 0.0042 vs 0.0056;
temperature 0.8: 31690 vs 31644 argmax tokens, mean logprob -0.0897 vs -0.0931 (128 requests, 32768 tokens; the texts differ). Selftest on b5cf66f7: 420 passed, 195 skipped. JSON valid 120 of 128 in both: all 8 failures of each engine are whitespace until the token limit after the `maxLength` cut the summary (the schema
grammar does not bound whitespace), 4 of 8 (ours) and 3 of 8 (`mtp4`) repeat when asked alone, so the model and the schema, not the batch or the trimmed steps. A first run with 128 requests (32 per kind) had one such JSON failure for us and none for `mtp4`. Single-sample
statistics, one server per engine. This closes D-156's untested list for 64 requests at seed-varied prompts; regex / choice grammars, tool calls and penalties are still untested.

**D-159 (2026-11-25) Last decoder layer computes only the rows something reads (`last_layer_tail`); the benchmark's outputs loop.** After the last layer's KV write, a prompt row that is not sampled from has no reader: the LM head and the MTP draft take the
logits rows only. `last_layer_tail` drops that row's query attention, `o_proj` and MLP in layer 47; KV for every row is written as before, requests of up to 128 rows (decode / verify windows) are complete, and the step runs in full with prompt logprobs, aux hidden states,
a CUDA-graphed forward or fewer than 512 rows. Same-GPU pairs `-ta6av7` (A) vs `-ta6av7-llt` (B), seed 0, n = 2, AB and BA, output tok/s B/A:

| workload | run 1 | run 2 | mean TTFT B/A |
|---|---|---|---|
| 8K x 16 | 1.010 | 1.015 | 0.977, 0.987 |
| 8K x 1 | 0.992 | 1.003 | 0.985, 0.980 |
| 8K x 64 | 1.015 | 1.015 | 0.995, 0.959 |
| 1K x 16 | 1.004 | 1.006 | 0.978, 0.963 |

8K x 1 is flat in throughput. p90 TTFT is too noisy at 64 requests to read (1.22, 0.88). Probes 8/8 in all 8 runs; divergences from the no-speculation reference are the same count as the lead's in each pair (3-4 of 8 prompts), all near ties. The server logs confirm the patch was active
(8515 of 8646 rows skipped in the first step).

Looping: the client sends `ignore_eos`, and 95-100% of the generated texts (2/160, 6/160, 2/640, 31/640 and 0/10 exceptions in the runs checked) reach an exact 64-token repeat, the median loop starting about a quarter into the output (local word-piece approximation, not the model's tokenizer).
Repeated text is easier to draft, so speculative engines, ours included, score higher here than they would on outputs that stop. How much of our adaptive-depth gain (D-149) comes from it is inferred, not measured. Drafting from the model's own repeated text was considered and not built.

Mixed gate (512 requests, 64 concurrent, two runs each of `-llt` and the lead): greedy tokens beyond 0.25 nats of 65536: 9 vs 8; logprobs 5 vs 6; JSON valid 244 of 256 both; no errors, wrong lengths or missing logprobs. The first `-llt` run had one greedy token 3.125 nats off (the lead's worst is 1.0, the recipe's 4.125); the repeat peaked at 0.53.
The gate does not save the token, so that one is unexplained; it did not recur and the recipe shows larger, so it is not counted against the patch.

Final confirmation with `-ta6av7-llt`: article recipe `mtp4` (A) vs it (B) at all eight workloads, seed 0, n = 2 (one AB, one BA); 16 runs, all valid, probes 8/8, 43 of 43 greedy divergences near-ties, the patch active in all 8 of our runs. Same columns as D-157:

| | B/A | mtp4 / article vLLM | calibrated / Backboard | uncalibrated / Backboard | p90 ours / Backboard (ms) |
|---|---|---|---|---|---|
| 1K x 1 | 1.941 | 1.018 | 1.154 | 1.175 | 75 / 70.6 |
| 1K x 4 | 1.621 | 1.013 | 1.086 | 1.100 | 140 / 80.4 |
| 1K x 16 | 1.397 | 1.023 | 0.986 | 1.008 | 220 / 169.3 |
| 1K x 64 | 1.167 | 1.002 | 0.999 | 1.001 | 364 / 367.5 |
| 8K x 1 | 1.761 | 1.032 | 1.063 | 1.097 | 503 / 501.7 |
| 8K x 4 | 1.614 | 1.018 | 1.037 | 1.056 | 798 / 565.8 |
| 8K x 16 | 1.414 | 1.021 | 0.987 | 1.007 | 1448 / 1040.0 |
| 8K x 64 | 1.278 | 1.010 | 1.034 | 1.044 | 2295 / 2040.3 |

Geometric mean 1.042 calibrated, 1.060 uncalibrated (D-157: 1.031, 1.045). Uncalibrated is above 1 at all eight; calibrated 1K x 16 and 8K x 16 are 1.3-1.4 % behind, 1K x 64 is level (0.999). One seed and two runs, so the last percent is noise: the -llt gain in the direct pairs above is 0.5-1.5 %, and
part of the 8K x 1 rise (1.727 to 1.761) is the mean acceptance of the generated text (10.2 here, 9.8 in the lead pairs), not the patch. p90 TTFT is above theirs at seven of eight (1K x 64 is 364 vs 367.5, mean of 393 and 335), and 8K x 16 reads 1509 and 1387 ms against 1101 and 1126 in D-157; earlier runs of our configs there range about 1050 to 1790 ms and in the direct lead pairs `-llt` read 1063 and 1196 against 1134 and 1181, so the swing is not the patch.
Not measured: lead vs `-llt` directly at 1K x 1, 1K x 4, 1K x 64 and 8K x 4.

Unit tests on the patch commit (`g4bench modal selftest`): 423 passed, 197 skipped. The 2 GPU tests `test_v2_patched_forward_on_gpu_mixed_batch` fail with and without this patch (`_V2_STATE` stays empty) and are not fixed.

**D-160 (2026-11-25) Decode at 16 requests is at the hardware floor; `kernels/trace_gaps.py`.** Torch profiles of `-ta6av7-llt` at 1K x 16 (`…-aad1`) and 8K x 16 (`…-14cb`), GPU kernels by time. 1K x 16 decode step (96 full tva
windows, 84 used): wall 31.11 ms, busy 31.03 ms, idle 0.08 ms, 1144 kernels; the ~1.8 ms that `trace_steps.py` left uncovered was kernels it did not match to a launch, not idle time. Target linears are about 16-17 ms against a
14.8 ms weight-read floor; attention 4.8 ms (6.6 at 8K), draft passes about 6 ms. Per layer: fused gate_up 177 us, down 95 + 4 (split-K reduce), qkv 51, o 28 + 4, attention 102, five small norm / rope / KV-write kernels 16 us.
Closing 1.3 % needs 0.4 ms; what is left above floor is the split-K reductions (about 0.4 ms), the small kernels (about 0.8 ms, launch-bound) and GEMM efficiency that D-139's sweep could not improve at these sizes without quantizing the weights, which is out of scope.
The 8K x 16 mixed profile holds two prefill steps with many kernels unmatched, so it says nothing about prefill. What could still move these points is draft acceptance: tried `sd1` (D-124), DFlash (D-131), trees and confidence ranking at 16 (D-120, D-148), all rejected. `sd1` was already trained on 75 % chat-templated prompts (`uc1`, ultrachat): held-out chat acceptance at depth 12 went
2.56 -> 2.64 while raw text went 5.42 -> 10.37, and served throughput fell 6-8 %. Held-out chat text accepts about 2.6 tokens per step against 6.3 at 1K x 16 in serving, where the outputs loop (D-159),
so a draft trained on genuine chat text has little to gain here and the gain that is there comes from the looping. Not retrained.

**D-161 (2026-11-26) Split-K FP8 draft attention (`draft_attn_fp8`, `…-llt-sk32-dfa`): adopted; chunked prefill rejected; target verify attention is at the floor.** The project's compute cap was raised (owner-approved, `src/g4bench/spend.py`).
Chunked prefill at 8K x 16 (`-c4k` / `-c3k`, chunks of 4096 / 3072): output tok/s B/A 1.000 / 0.992 and 0.993 / 0.997, TTFT worse; rejected. Draft sliding split-K threshold `G4_SPLITK_T_SLIDING` (8 in the lead) raised:
64 (`-sk64`) 1K x 16 1.010 / 1.016, 8K x 16 1.002 / 0.994, 1K x 64 0.988 / 0.986, 8K x 64 0.989 / 0.988; 16 (`-sk16`) 1K x 16 1.000 / 1.002; 32 (`-sk32`) 1K x 16 1.006 / 1.013, gates clean. `-sk32` kept as the base.
`draft_attn_fp8_rt.py` (`G4_DRAFT_ATTN_FP8=1`): Triton split-K decode attention for the draft's 3 sliding layers and 1 full layer that reads the FP8 KV copy (D-140) directly, two sliding layers per program pair, a fixed
workspace (about 6 MiB per kind) and variants compiled at start-up; falls back to vLLM's kernel for trees (<= 4 requests), q_len > 8 and other layer settings. Kernel bench per draft step: 0.80 ms at 1K x 16, 1.27 ms at 8K x 16, 0.64 / 0.84 ms
at 1K / 8K x 64 saved against vLLM; GPU check 56/56 cases within 0.0156 of vLLM (one BF16 step). Same-GPU pairs `-sk32` (A) vs `-sk32-dfa` (B), seed 0: 1K x 16 1.010 / 1.020, 8K x 16 1.004 / 1.004, 8K x 64 1.004 / 1.007,
1K x 64 1.041 / 1.008 (the first A ran low). Probes 8/8; divergences from the no-speculation reference are near ties, as for the lead. Mixed gates: at 16 requests (256) greedy 4 beyond near tie (max 3.125 nats), logprobs 3 (max 0.625),
JSON 58/64; at 64 (256) greedy 1 (max 1.0), logprobs 0, JSON 61/64. The draft does not decide which tokens are kept, so these are batch-shape numerics. Selftest 423 passed, 197 skipped.
Confirmation, article recipe `mtp4` (A) vs `-sk32-dfa` (B), seed 0, n = 2, calibrated (B/A x the article's figure / Backboard): 1K x 1 1.161, 1K x 4 1.078, 1K x 16 0.992, 1K x 64 1.002, 8K x 1 1.062, 8K x 4 1.049, 8K x 16 0.992,
8K x 64 1.041; geomean 1.046, ahead at 6 of 8. p90 TTFT is behind Backboard at all eight (within 1 % at 1K x 1 and 8K x 1).
Target verify attention (`kernels/target_attn_bench.py`, `src/g4bench/patches/target_attn_rt.py`, bench `…-ce7e43`): this card reads 1.54 TB/s; the served Gluon tva kernel takes 96.8 us per sliding layer at 16 requests against a
90.8 us paged-read floor, so the 40 sliding layers are at the floor. Full layers (8) are compute-bound in the mma_v2 design (81.7 / 325 us at 1.5K / 8.7K context); a stream-K kernel saves about 6 us per layer, 0.05 ms per step: not integrated.
At 64 x 8704 three splits for the full layers measure 817 against the served 918 us (no gain at 1.5K); not tried in serving.

**D-162 (2026-11-26) Epilogue-tuned fused gate_up kernel for prefill (`-gu`); mixed-step rest on tva rejected; ahead at all eight workloads.**
8K prefill step profile (`kernels/prefill_step_profile.py`, 467 ms, 99.5% busy): fused gate_up 42% at 409 TFLOPS, down 22% (392), prefill attention 53.5% (sliding) / 60% (full) of peak, the mixed step's decode rows 9.7 ms,
norm / RoPE / KV writes 9.3 ms. The gate_up kernel's epilogue (per-element fp32 division in GELU_tanh) was the limit: `kernels/cute_gemm/fused_gemm_pp.py` (`Sm120FusedMlpPPKernel`) tunes it, and `G4_FUSED_MLP_PP=1` uses it at
>= 3072 rows (256x128x64 tiles when they pad no more than 128x256, else 128x256x64 with a 2x4 atom layout); below that, at verify sizes, and for unaligned strides the served kernel runs as before. Bit-identical to it
(`kernels/fused_mlp_pp_patch_check.py`); 1.027x at M = 4096, 1.025x at 7234, 1.029x at 8704 (`kernels/fused_mlp_pp_bench.py`). A cluster-multicast variant deadlocked and is not built.
Mixed-step rest on tva (`G4_PFA_REST_TVA=1`, `prefill_attn_g4.py` `run_rest_tva`): the decode / verify rows of mixed steps run the tva kernel with the chain mask instead of unified_attention; 11.05 -> 5.58 ms of
attention per mixed step, 16/16 cases match (`kernels/pfa_rest_tva_check.py`). Same-GPU pairs `-sk32-dfa` (A) vs `-sk32-dfa-rt` (B), seed 0: 8K x 16 1.003 / 0.990, 1K x 16 0.990 / 1.000, 8K x 64 1.004 / 1.003,
1K x 64 1.007 / 0.996; flat, kept off. `-sk32-dfa` vs `-sk32-dfa-rt-gu`: 8K x 16 1.007 / 1.021, 8K x 64 1.011 / 1.011, so the gain is the gate_up kernel; `-gu` (lead + `G4_FUSED_MLP_PP` only) is the new lead.
No gates rerun: the kernel is bit-identical. Selftest: an assertion in the new rest-on-tva test re-applied the prefill patch after tree_attn, an order the image never uses; removed.
Confirmation, article recipe `mtp4` (A) vs `-sk32-dfa-gu` (B), seed 0, n = 2, calibrated (B/A x the article's figure / Backboard): 1K x 1 1.160, 1K x 4 1.088, 1K x 16 1.017, 1K x 64 1.001, 8K x 1 1.044, 8K x 4 1.086,
8K x 16 1.008, 8K x 64 1.049; geomean 1.055, ahead at all 8. 1K x 64 and 8K x 16 are within run-to-run noise of par (D-161 measured them at 1.002 and 0.992), and 1K x 16 moved from 0.992 more than the kernel alone explains.
p90 TTFT (mean of two runs) is lower than Backboard's at 1K x 64 (346 vs 367.5 ms) and 8K x 1 (498 vs 501.7), higher at the other six.

**D-163 (2026-11-26) TTFT work, generic levers only: M-tiled gate_up and a CuTe dense kernel for prefill (`G4_FUSED_MLP_MT`, `G4_PREFILL_DENSE`), kept opt-in; the lead stays `-gu`.** The owner raised the project's compute cap for TTFT work (`src/g4bench/spend.py`) and kept admission holds and other closed-loop levers out (D-134).
Where TTFT goes: the first token leaves before the drafter (D-097, D-135); a 1K prefill step is about 61 ms, about 50 of them GEMMs; at 4 or more requests the gap to Backboard is a one-step admission lag plus collisions with running steps, set by when the closed-loop client sends the next request (D-126), which only a hold would change.
So the remaining generic lever is the prefill step itself. `kernels/cute_gemm/dense_gemm_pp.py` is a dense BF16 GEMM on the PP gate_up mainloop (D-162); `src/g4bench/patches/prefill_dense.py` (`G4_PREFILL_DENSE=1`) routes the decoder layers' qkv / o / down projections through it (opaque op `g4pdg.linear`) where a 128-row-bucket table
measured it faster than cuBLAS, between `G4_PREFILL_DENSE_MIN_M` (768) and `G4_PREFILL_DENSE_MAX_M` (3072) rows, and cuBLAS everywhere else. `G4_FUSED_MLP_MT=1` gives gate_up an M-dependent tile below 3072 rows. Bench (`kernels/dense_gemm_pp_bench.py`): at 8.6-8.7K rows cuBLAS is already at 380-405 TFLOPS and the best tiles save 1.2-1.6 ms of a 480 ms forward,
so 8K steps keep cuBLAS (the cap; an uncapped 8K x 1 pair also had lower acceptance, 9.76 vs 10.18, though the lead's own acceptance varies that much across containers). `kernels/prefill_dense_check.py`: 0 dense-kernel outputs differ from the unpatched path. Same-GPU pairs `-gu` (A) vs `-gu-pdt` (both flags, B), seed 0, output tok/s B/A and p90 TTFT B/A:
1K x 1 1.018 / 1.000 / 0.992 / 1.007, p90 0.970 / 0.987 / 0.959 / 0.943; 1K x 16 0.991 / 1.004, p90 0.957 / 0.988 (mean 0.962 / 0.972); 1K x 4 1.011 / 1.031, p90 1.132 / 0.969; 8K x 1 (capped) 1.013 / 0.998, p90 1.000 / 0.959; 8K x 4 1.012 / 1.055, p90 0.952 / 1.749 (noise).
Gate at 16 requests (256): probes 8/8; greedy equivalence 4/8 identical, the rest near ties, as the lead; mixed greedy 7 beyond near tie (max 3.875 nats; the lead had 4, max 3.125), logprobs 0 (max 0.25), JSON 60/64.
Confirmation `mtp4` (A) vs `-gu-pdt` (B), seed 0, n = 2, calibrated: 1K x 1 1.143, 1K x 4 1.092, 1K x 16 1.015, 1K x 64 1.009, 8K x 1 1.036, 8K x 4 1.073, 8K x 16 1.008, 8K x 64 1.035; geomean 1.051, ahead at 8, within noise of D-162. Its p90 TTFT at 4 or more requests spread as wide as 576 vs 1022 ms for one config at 8K x 4.
A 1-6 % p90 cut at 1K is real in the direct pairs but smaller than that spread, and the greedy numerics widened, so both flags stay off and the published table stays D-162's.
Selftest at 17:46Z caught a layer filter that matched name parts exactly, so `vision_tower` layers and `embedding_projection` passed; fixed (a decoder layer is required and names containing draft / vision / audio / embed are skipped). Vision layers never run for text and that projection had no table entry (fallback to `F.linear`), so serving results are unaffected; confirmation jobs after the first ran with the fix.

**D-164 (2026-12-20) Backboard re-published its revised numbers; the README reports v2 against vLLM's MTP recipe and v1.** Re-reading https://backboard.io/blog/gemma-4-revisited on 2026-12-20: title "Up to 2.51x" (was 2.38x), page metadata Dec 18 19:15Z, byline still Nov 18, both "Backboard best" columns changed, no changelog; transcribed to `configs/targets/backboard-2026-12-18.json` (`TARGETS_V3`, `tests/test_targets_v3.py` recomputes the printed multiples).
The D-162 lead against it, through the same calibration: 1K x 1 1.083, 1K x 4 1.042, 1K x 16 1.017, 1K x 64 0.963, 8K x 1 0.987, 8K x 4 1.058, 8K x 16 1.006, 8K x 64 1.029; geomean 1.022, at par. p90 TTFT is lower at 1K x 64 (346 vs 367.7 ms) and 8K x 1 (498 vs 515.6), higher at the other six.
The owner chose to publish v2 as a revisit of the project, measured against the vLLM MTP recipe in same-GPU pairs and against v1, with Backboard named only as the source of the workloads. From the seed-0 pairs `mtp4` (A) vs the lead (B), n = 2: geomean 1.525 (1.170-1.950); v1 (`best-e8-pfa2-sync-hybtok`) vs the same recipe, n = 1-4: geomean 1.221 (1.073-1.334); v2 / v1 1.249, up to 1.575 at 1K x 1. p90 TTFT B/A below 1 at all eight.

**D-165 (2026-12-20) The lead against vLLM without speculation (`vllm-0.33.0-nospec`): up to 6.77x, geomean 3.759; the published headline.** The owner chose to lead the release with the comparison people run, vLLM 0.33.0 as it ships (BF16, no speculative decoding, async scheduling, prefix caching off as in the article recipe). Same-GPU pairs `nospec` (A) vs the D-162 lead (B), seed 0, one pair in each order per workload (`backboard-repro-shared` matrix; 1K x 1 needed two jobs, AB then BA, because one pair fills the default reservation; the long workloads ran with `--max-usd 6` or `8`, under the per-job cap). Output tok/s B/A: 1K x 1 6.797 / 6.743, 1K x 4 5.444 / 5.370, 1K x 16 4.043 / 4.078, 1K x 64 2.688 / 2.690, 8K x 1 5.620 / 5.621, 8K x 4 3.754 / 3.990, 8K x 16 2.571 / 2.554, 8K x 64 1.789 / 1.788. Correctness gate in the first 1K x 1 job: probes 8/8, greedy equivalence PASS, 8/8 identical.
p90 TTFT B/A (mean of the pair means): lower at 1K x 1 (76 vs 88 ms), 8K x 1 (494 vs 642) and 8K x 16 (1250 vs 1417), higher at 1K x 4 (149 vs 113), 1K x 16 (206 vs 177), 1K x 64 (417 vs 341), 8K x 4 (818 vs 719) and 8K x 64 (2852 vs 2651). Request 0 of the 1K x 1 AB pair: 906 tokens in 2.239 s (B) and 16.717 s (A); when B finishes, A has streamed 118 tokens.
Also: `spend.modal_billing` reads Modal's billing in 30-day windows, since Modal began refusing daily reports longer than 31 days.
