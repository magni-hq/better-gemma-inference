"""Image patch ``adaptive_verify``: confidence-ranked verification for the Gemma 4 + MTP chain steps (D-148).

Target: ``vllm/v1/worker/gpu/model_runner.py`` (v0.33.0, Model Runner V2). This file is also the runtime, loaded by
path (``/opt/g4patches/adaptive_verify.py``) only when ``G4_ADAPT_VERIFY`` is set; unset = upstream.

The scheduler drafts K tokens per request (vLLM's num_speculative_tokens_per_batch_size table), and a verify step
checks only the globally best ``budget`` draft slots of the batch, ranked by survival = cumprod of the draft's own
rank-1 probability (mtp_draft_head_q's stats buffers, which tree_spec already fills on every draft pass). Only which
drafts are verified changes, so greedy outputs do not.

``G4_ADAPT_VERIFY = "lo:hi:K:per[,...]"``: a step with lo..hi draft-carrying requests, all carrying <= K drafts and at
least one carrying K, verifies at most round(per * requests) drafts in total. Every other step (trees, other batch
sizes, other depths) is untouched. Mixed prefill + decode steps are trimmed too.

How: vLLM 0.33 has the whole device-side path for DSpark's adaptive verification (gpu/spec_decode/
adaptive_verification.py): ``prepare_inputs`` takes trimmed token counts (``compact_batch``), then overwrites
query_start_loc / cu_num_logits on the device (``reallocate_drafts``); input ids, positions, seq_lens, logits rows,
the rejection sampler (accepted <= admitted, num_rejected = logits rows - sampled) and ``post_update`` all follow the
device arrays, and the scheduler already computes rejected = scheduled - accepted. ``Manager`` implements that
interface with a fixed budget (no cost model, no host copy of the confidences), and is installed AFTER
ModelCudaGraphManager is built, so the uniform-decode graphs stay; the varlen ones are appended:

  * one FULL graph per (R, R + budget(R) tokens, max_query_len K + 1) for R in steps of 8. The chain attention
    (tva, causal mask) takes each request's row count from the device query_start_loc and skips empty row blocks, so
    one capture serves any split of the budget. Candidates are placed after the uniform FULL graphs of a token count
    and before the piecewise ones.
  * draft pass 0: a trimmed step is not uniform, so its draft prefill has no FULL graph; it runs on each request's
    last accepted row only (mtp_draft_prefill_last, via tree_spec's ``force_last_row``), R rows instead of R * (K + 1).

Host arrays of a trimmed step: total tokens exact, per-request split arbitrary (the first request gets K drafts so a
consumer's max row count stays an upper bound). ``input_batch.num_scheduled_tokens`` keeps the scheduled counts.
"""

from __future__ import annotations

import logging
import os
import pathlib

NAME = "adaptive_verify"
MODULE = "vllm"
RELPATH = "v1/worker/gpu/model_runner.py"
MARKER = "# g4bench:adaptive_verify"
ENV = "G4_ADAPT_VERIFY"
RUNTIME_PATH = str(pathlib.Path(__file__).resolve())
logger = logging.getLogger("vllm.g4patch." + NAME)

# --------------------------------------------------------------------------------------------------- text patch
HELPER_ANCHOR = """\


class GPUModelRunner(LoRAModelRunnerMixin):
"""
HELPER_TEMPLATE = """\


{marker} (g4inference-optimization-lab image patch): confidence-ranked
# verification of chain drafts when {env} is set. Unset: upstream.
def _g4_av_install(runner):
    import os

    if not os.environ.get("{env}", "").strip():
        return
    import importlib.util
    import sys

    name = "g4patch_runtime_{name}"
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, {runtime!r})
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    mod.install(runner)
"""

INSTALL_ANCHOR = """\
        if self.cache_config.kv_sharing_fast_prefill and self.pcp_manager is None:
            self.fast_prefill = FastPrefillHelper(
"""
INSTALL_NEW = f"""\
        _g4_av_install(self)  {MARKER}
        if self.cache_config.kv_sharing_fast_prefill and self.pcp_manager is None:
            self.fast_prefill = FastPrefillHelper(
"""


class PatchError(RuntimeError):
    pass


def edits(runtime_path: str = RUNTIME_PATH):
    helper = HELPER_TEMPLATE.format(marker=MARKER, env=ENV, name=NAME, runtime=runtime_path)
    return ((HELPER_ANCHOR, helper + HELPER_ANCHOR), (INSTALL_ANCHOR, INSTALL_NEW))


def patch_text(src: str, runtime_path: str = RUNTIME_PATH) -> tuple[str, bool]:
    """Return (patched source, changed). Idempotent; raises PatchError unless each anchor occurs exactly once."""
    eds = edits(runtime_path)
    if MARKER in src:
        for _, new in eds:
            if src.count(new) != 1:
                raise PatchError(f"{NAME}: file carries the marker but a patched block is missing or duplicated")
        return src, False
    out = src
    for anchor, new in eds:
        n = out.count(anchor)
        if n != 1:
            raise PatchError(f"{NAME}: anchor found {n} times (expected exactly 1):\n{anchor}")
        out = out.replace(anchor, new, 1)
    return out, True


# ------------------------------------------------------------------------------------------------------ config
class Rule:
    """lo..hi draft-carrying requests drafting ``k`` each -> at most round(per * requests) verified drafts."""

    def __init__(self, lo: int, hi: int, k: int, per: float):
        if not (1 <= lo <= hi and k >= 2 and 0 < per <= k):
            raise ValueError(f"{ENV}: bad rule {lo}:{hi}:{k}:{per}")
        self.lo, self.hi, self.k, self.per = lo, hi, k, per

    def budget(self, n: int) -> int:
        return int(n * self.per + 0.5)

    def __repr__(self):
        return f"{self.lo}-{self.hi} requests: K {self.k}, {self.per:g} drafts per request"


def parse_rules(raw: str) -> list[Rule]:
    rules = []
    for item in filter(None, (x.strip() for x in raw.split(","))):
        parts = item.split(":")
        if len(parts) != 4:
            raise ValueError(f"{ENV}: {item!r} is not lo:hi:K:drafts_per_request")
        rules.append(Rule(int(parts[0]), int(parts[1]), int(parts[2]), float(parts[3])))
    rules.sort(key=lambda r: r.lo)
    for a, b in zip(rules, rules[1:]):
        if a.hi >= b.lo:
            raise ValueError(f"{ENV}: rules overlap: {a} / {b}")
    return rules


def pick_budget(rules, drafts) -> int | None:
    """Draft budget of a step with per-request draft counts ``drafts`` (host ints); None = do not trim."""
    nd = [int(d) for d in drafts if d > 0]
    n = len(nd)
    for r in rules:
        if r.lo <= n <= r.hi:
            if max(nd) != r.k:
                return None
            b = r.budget(n)
            return b if b < sum(nd) else None
    return None


def host_split(budget: int, caps) -> list[int]:
    """Host-side stand-in split of ``budget`` drafts over requests with ``caps`` drafts: the exact total, each <= its
    cap, the first request at its cap (so max(split) bounds every device-side count)."""
    caps = [int(c) for c in caps]
    out = [0] * len(caps)
    left = int(budget)
    if caps:
        first = max(range(len(caps)), key=lambda i: caps[i])
        out[first] = min(caps[first], left)
        left -= out[first]
        i, n, idle = 0, len(caps), 0
        while left > 0 and idle < n:
            if out[i] < caps[i]:
                out[i] += 1
                left -= 1
                idle = 0
            else:
                idle += 1
            i = (i + 1) % n
    if left:
        raise ValueError(f"budget {budget} exceeds the {sum(caps)} scheduled drafts")
    return out


def capture_shapes(rules, max_tokens: int, step: int = 8) -> list[tuple[int, int, int]]:
    """(requests, tokens, max query length) of the varlen decode graphs: multiples of ``step`` (and the rule's hi)."""
    out = []
    for r in rules:
        sizes = {x for x in range(-(-r.lo // step) * step, r.hi + 1, step)} | {r.hi}
        for n in sorted(sizes):
            tok = n + r.budget(n)
            if tok <= max_tokens:
                out.append((n, tok, r.k + 1))
    return out


def insert_candidate(lst, desc, is_full) -> None:
    """Put a varlen FULL desc after every FULL desc already in a candidate list and before the piecewise ones."""
    i = 0
    while i < len(lst) and is_full(lst[i]):
        i += 1
    lst.insert(i, desc)


def add_graphs(manager, rules, full_mode, desc_cls) -> list:
    """Append the varlen decode descriptors to a ModelCudaGraphManager before capture. Returns them."""
    max_tokens = int(manager.compilation_config.max_cudagraph_capture_size or 0)
    descs = []
    for n, tok, mq in capture_shapes(rules, max_tokens):
        if n <= manager.max_num_reqs:
            descs.append(desc_cls(cg_mode=full_mode, num_tokens=tok, num_reqs=n, max_query_len=mq))
    if not descs or full_mode not in manager._capture_descs:
        return []
    cap = manager._capture_descs[full_mode] + descs
    cap.sort(key=lambda d: d.num_tokens, reverse=True)
    manager._capture_descs[full_mode] = cap
    for rule in rules:
        mine = sorted((d for d in descs if d.max_query_len == rule.k + 1 and rule.lo <= d.num_reqs <= rule.hi),
                      key=lambda d: d.num_tokens)
        start = rule.lo
        for d in mine:  # the smallest graph that holds the step, like the uniform ones
            for i in range(start, d.num_tokens + 1):
                insert_candidate(manager._candidates.setdefault((i, 0), []), d, lambda c: c.cg_mode == full_mode)
            start = d.num_tokens + 1
    return descs


# ------------------------------------------------------------------------------------------------------ runtime
def admit(conf, capacities, budget: int):
    """Per-request admitted draft counts: the ``budget`` best (request, depth) slots by cumprod(conf), depth < its
    capacity. conf fp32 [R, K], capacities int32 [R]; budget <= capacities.sum(). Ties go to the shallower slot."""
    import torch

    R, K = conf.shape
    j = torch.arange(K, device=conf.device)
    surv = torch.nan_to_num(conf, nan=0.0).clamp(0.0, 1.0).cumprod(1)
    # strictly decreasing along a request, so a global top-k admits prefixes even on fp ties (survival 1.0 or 0.0)
    surv = surv - j * 1e-6
    surv = surv.masked_fill(j[None, :] >= capacities[:, None], float("-inf"))
    win = surv.flatten().topk(budget, sorted=False).indices
    mask = torch.zeros(R * K, dtype=torch.int32, device=conf.device)
    mask.index_fill_(0, win, 1)
    return mask.view(R, K).sum(1, dtype=torch.int32)


class Manager:
    """The AdaptiveVerificationManager interface the v0.33.0 model runner calls, with fixed per-step budgets."""

    def __init__(self, runner, rules, p1):
        import torch

        self.rules = rules
        self.runner = runner
        self.p1 = p1                                  # [rows, depth]: draft rank-1 probability per (batch row, depth)
        self.k = max(r.k for r in rules)
        if self.k > p1.shape[1]:
            raise RuntimeError(f"{NAME}: K {self.k} > {p1.shape[1]} depths in the draft head's stats buffers")
        self.bonus = int(runner.model_state.num_new_sampled_tokens_per_step)
        dev = runner.device
        n = int(runner.max_num_reqs)
        self.query_start_loc = runner.input_buffers.query_start_loc
        self.conf = torch.ones((n, self.k), dtype=torch.float32, device=dev)
        self.cu_logits = torch.zeros(n + 1, dtype=torch.int32, device=dev)
        self.budget = None
        self.tree = None                              # tree_spec runtime (force_last_row), looked up lazily
        self.steps = self.trimmed = 0

    # -- calls outside a step
    def add_request(self, req_idx: int) -> None:
        self.conf[req_idx].fill_(1.0)

    def batches_to_profile(self, capture_sizes):
        return []

    def set_initial_cost_curves(self, samples) -> None:
        pass

    # -- before dispatch: token count of the step
    def get_num_tokens(self, num_tokens_per_req, draft_tokens) -> int:
        total = sum(num_tokens_per_req.values())
        drafts = [len(draft_tokens.get(r, ())) for r in num_tokens_per_req]
        self.budget = pick_budget(self.rules, drafts)
        self.steps += 1
        if self.budget is None:
            return total
        self.trimmed += 1
        return total - sum(drafts) + self.budget

    # -- prepare_inputs
    def compact_batch(self, num_draft_tokens_per_req, num_scheduled_tokens, cu_num_logits_np):
        rs = getattr(self.runner, "rejection_sampler", None)
        if rs is not None:   # logprobs: per-request boundaries of a trimmed batch live on the device only
            rs.enable_adaptive_verification = self.budget is not None
        self._force_last_row(self.budget is not None)
        self._caps = num_draft_tokens_per_req
        self._cu_np = cu_num_logits_np
        if self.budget is None:
            return num_scheduled_tokens, cu_num_logits_np
        split = num_draft_tokens_per_req.copy()
        n_v = int((num_draft_tokens_per_req > 0).sum())
        if not (num_draft_tokens_per_req[:n_v] > 0).all():
            raise RuntimeError(f"{NAME}: draft-carrying requests do not lead the batch")
        split[:n_v] = host_split(self.budget, num_draft_tokens_per_req[:n_v])
        self._non_draft = num_scheduled_tokens - num_draft_tokens_per_req
        return self._non_draft + split, cu_num_logits_np

    def reallocate_drafts(self, req_ids, idx_mapping):
        import torch

        from vllm.utils.torch_utils import async_tensor_h2d

        caps_np = self._caps
        n = int(idx_mapping.shape[0])
        if self.budget is None:
            cu = async_tensor_h2d(self._cu_np, device=idx_mapping.device)
            return cu, self.query_start_loc, int(caps_np.sum()), None
        caps = async_tensor_h2d(caps_np, device=idx_mapping.device).to(torch.int32)
        non_draft = async_tensor_h2d(self._non_draft, device=idx_mapping.device).to(torch.int32)
        adm = admit(self.conf[idx_mapping], caps, self.budget)
        self.cu_logits[:1].zero_()
        torch.cumsum(adm + self.bonus, dim=0, out=self.cu_logits[1:n + 1])
        q = self.query_start_loc
        q[:1].zero_()
        torch.cumsum(adm + non_draft, dim=0, out=q[1:n + 1])
        q[n + 1:].fill_(int(self._non_draft.sum()) + self.budget)
        return self.cu_logits[:n + 1], q, self.budget, None

    # -- after propose
    def record_confidences(self, confidence_probs, input_batch) -> None:
        n = int(input_batch.num_reqs)
        self.conf[input_batch.idx_mapping] = self.p1[:n, :self.k]

    def _force_last_row(self, on: bool) -> None:
        if self.tree is None:
            import sys

            mod = sys.modules.get("g4patch_runtime_tree_spec")
            self.tree = mod.runtime() if mod is not None else False
        if self.tree:
            self.tree.force_last_row = on


def install(runner) -> None:
    """Called in initialize_kv_cache right after ModelCudaGraphManager was built (profiling pass and real pass)."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    rules = parse_rules(os.environ.get(ENV, ""))
    if not rules or runner.adaptive_verification is not None:
        raise RuntimeError(f"{NAME}: no rules, or the engine's own adaptive verification is on")
    spec = runner.speculator
    if spec is None or type(spec).__name__ != "Gemma4Speculator":
        raise RuntimeError(f"{NAME}: {ENV} needs the Gemma 4 MTP speculator, got {type(spec).__name__}")
    if getattr(runner, "batch_sharder", None) is not None or runner.pcp_manager is not None:
        raise RuntimeError(f"{NAME}: single-GPU serving only")
    table = getattr(runner.vllm_config.speculative_config, "num_speculative_tokens_per_batch_size", None) or []
    for r in rules:
        ks = {int(k) for lo, hi, k in table if int(lo) <= r.hi and int(hi) >= r.lo}
        if ks != {r.k}:
            raise RuntimeError(f"{NAME}: rule {r} but the draft table schedules {sorted(ks)} there")
    dhq = getattr(getattr(spec, "model", None), "_g4_dhq", None)
    if dhq is None:
        raise RuntimeError(f"{NAME}: needs the mtp_draft_head_q runtime (G4_DRAFT_HEAD_Q)")
    st = dhq.stats
    if st is None or st["rows"] < int(runner.max_num_reqs) or st["depth"] < max(r.k for r in rules):
        raise RuntimeError(f"{NAME}: the draft head's stats buffers are missing or too small (tree_spec binds them)")
    runner.adaptive_verification = Manager(runner, rules, st["p1"])
    descs = add_graphs(runner.cudagraph_manager, rules, CUDAGraphMode.FULL, BatchExecutionDescriptor)
    logger.info("g4bench adaptive_verify: %s; %d varlen decode graphs %s", rules, len(descs),
                [(d.num_reqs, d.num_tokens, d.max_query_len) for d in descs])
