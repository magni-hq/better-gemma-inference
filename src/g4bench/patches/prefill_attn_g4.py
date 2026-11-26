"""Image patch ``prefill_attn_g4``: Gemma 4 prefill attention (q_len > 8 per request) on a packed-head Triton kernel.

Target: ``vllm/v1/attention/backends/triton_attn.py`` of the pinned image (vLLM v0.33.0; byte-identical to
github.com/vllm-project/vllm tag v0.33.0, 885 lines, sha256 53b221f99c54b6bc...cb223; the same file
``splitk_per_group`` patches - the two patches' anchors are disjoint, so they apply in either order). This file is
ALSO the runtime: the image build copies ``src/g4bench/patches`` to ``/opt/g4patches`` before ``apply.py`` runs,
``patch_text`` embeds this file's absolute path, and the patched backend loads it with ``importlib`` by path only
when ``G4_PREFILL_ATTN=1`` (as ``mtp_draft_head_q`` does). The kernel is kernels/prefill_attn.py's
``_prefill_attn_fwd`` extended to vLLM's paged KV cache and a varlen batch (see "Kernel" below).

Why: vLLM's unified attention runs every prefill chunk on its 2D kernel with BLOCK_M = 16 (token, head) rows per
program; for Gemma 4's global layers (16 q : 1 KV head, head_dim 512) that is one query token per program, so each
token streams its whole causal KV prefix alone. The packed kernel loads each K/V tile once for BLOCK_M / G tokens x
G heads (G = q heads per KV head). Gain unmeasured until kernels/prefill_attn_bench.py has run.

vLLM path (v0.33.0, line numbers of the pinned file): ``TritonAttentionImpl.forward`` (579-736) views the cache
``[num_blocks, num_kv_heads, block_size, 2*hs]`` as ``kv_cache.transpose(1, 2).split(hs, -1)`` (655-657): key_cache /
value_cache ``[num_blocks, block_size, num_kv_heads, hs]`` with arbitrary block/slot/head strides, last dim
contiguous. Token j of request r lives at ``block_table[r, j // block_size]``, slot ``j % block_size``
(block_size = ``value_cache.shape[1]``, per KV-cache group). ``query_start_loc`` (cu_seqlens_q, [num_reqs + 1]) and
``seq_lens`` (seqused_k: context + this step's tokens) describe a mixed batch; ``sliding_window`` is
``(window - 1, 0)`` (key j visible to query position p iff p - j < window). ``unified_attention``
(ops/triton_unified_attention.py 828-1230) picks 2D/3D on host: 3D needs max_seqlen_q <= MAX_3D_QUERY_LEN = 8
(1077-1088), so any batch with a q_len > 8 request runs ALL its requests on the 2D kernel today.

Batch split (why sub-batching, not "run vLLM then overwrite"): overwriting would run every prefill row twice and
could never beat upstream. vLLM's kernel cannot skip arbitrary requests (the q-block grid is derived from
``query_start_loc``), but it runs any contiguous request prefix exactly: ``cu_seqlens_q[:n+1]``, ``seq_lens[:n]``,
``block_table[:n]``, ``query[:cu[n]]`` (absolute token offsets from 0, no rebasing). Model Runner V2 sorts every
batch "verification/decode -> short_extend -> prefill" (worker/gpu/model_runner.py 2507-2519,
``sort_batch_req_ids``: requests with draft tokens first, then non-draft requests by ascending num tokens), so the
requests with q_len <= 8 are a prefix and those with q_len > 8 a suffix (q_len 0 padding may follow). Per step,
host only (``plan``, called from ``build()`` with ``query_start_loc_cpu``, no device sync): requests with
q_len > 8 -> custom kernel (rows written in place); the leading q_len <= 8 requests -> the unchanged
``unified_attention`` call on that prefix (now eligible for its 3D split-K path, like a pure decode batch). If a
q_len 1..8 request follows a prefill (another runner/ordering), ``plan`` returns None: upstream for the whole batch.
Adaptive verification may trim draft lengths on device only; vLLM guarantees the decode/prefill split point and
the prefill lengths stay host-correct (v1/attention/backend.py 217-229), and the custom kernel reads q offsets and
seq lens from the device tensors anyway.

Edits (pure insertions; markers ``# g4bench:prefill_attn_g4``):
  1. after ``logger = init_logger(__name__)`` (54): ``_g4_pfa()``: None unless G4_PREFILL_ATTN=1 (cached per
     process); otherwise this module, loaded by path.
  2. ``TritonAttentionMetadata`` (93): field ``g4_pfa = None`` (the step's plan).
  3. ``build()`` before ``return attn_metadata`` (300): ``if max_query_len > 8`` and enabled: ``plan(...)``.
  4. ``forward()`` before ``unified_attention(`` (697): ``run_prefill`` launches the custom kernel for the plan's
     prefill requests and returns the prefix to hand to vLLM (or None = upstream for this layer/batch); the
     upstream call then runs with ``num_actual_tokens``/``cu_seqlens_q``/``seqused_k``/``block_table``/
     ``max_seqlen_q``/``k_descale``/``v_descale`` cut to that prefix (skipped when the prefix is empty).
Unset env: ``_g4_pfa()`` is None, the plan is never built, ``g4_pfa`` stays None, upstream byte-for-byte behaviour.

CUDA graphs: a batch with a prefill is never ``decode_graph_eligible`` in Model Runner V2 (model_runner.py
1357-1368), so with the default FULL_AND_PIECEWISE mode it never replays a FULL decode graph: it runs PIECEWISE
(``mixed_mode``; worker/gpu/cudagraph_utils.py 351-368) or eager, and
``vllm::unified_attention_with_output`` is a splitting op (config/compilation.py 768-769, 1184), i.e. this forward
runs eagerly between graph pieces - the host plan, pinned H2D copy of the work table and the grid are per step.
Uniform decode/verify batches (q_len <= 7 with MTP 6) have max_query_len <= 8: no plan, nothing changes inside the
FULL decode graphs. Safety net for cudagraph_mode FULL (mixed batches captured as FULL graphs) or any other
capture: ``run_prefill`` returns None while ``torch.cuda.is_current_stream_capturing()``, so a captured graph only
ever contains the upstream kernel (replays stay correct; the patch is then simply inactive for those batches).
No ``.item()`` / host sync on the GPU path (work table via pinned ``non_blocking`` copy).

Fallbacks: per batch (logged once each) - stream capture, a per-sequence causal tensor, multimodal prefix ranges
(images), R-SWA, an unordered batch, a stale plan (metadata reused with other lengths). Per layer (logged once per
shape) - head_dim / group size no variant supports. Static layer features this kernel does not implement raise
(quantized KV cache, alibi, sinks, logit soft-cap, chunked local attention, fused output quant, tensor
descriptors): a requested patch never silently degrades on a layer it would compute wrong.

Kernel (``_g4_pfa_fwd``): one program per (work item, dv block) x KV head; a work item is (request, row block) from
a host-built table sorted latest-row-block-first (longest causal prefix first). Row r of a block = (token r // G,
head r % G) of the KV head's group; K/V tiles of BLOCK_N tokens are gathered through the block table per token
(``block_table[req, j // BLOCK_SIZE]``, int64 addressing), so a tile may span cache blocks. Three loops per row
block as in kernels/prefill_attn.py: window edge (masked), fully visible (no masks), causal diagonal + tail
(masked). Online softmax in exp2, fp32 accumulators, P cast to the KV dtype for the PV MMA, as vLLM. Without
Triton/CUDA the same plan runs ``prefill_torch`` (dense gather + softmax per request; CPU tests).

Variants: ``G4_PREFILL_ATTN_GLOBAL`` / ``G4_PREFILL_ATTN_SLIDING`` name a variant (tables below, copied from
kernels/prefill_attn.py); the defaults are placeholders until the bench picks the winners.

v2 (names ``v2:gl_*``, from kernels/prefill_attn_v2.py): the Gluon mma_v2 FA2 kernel (``_g4_pfa_gl_fwd``) on the
same plan / work table / grid ``(n_work, num_kv)`` (no dv split: the warp grid [WM, WN] splits head_dim). Q tile ->
shared memory once (cp.async); K/V tiles of BLOCK_N tokens by cp.async with the paged gather in the address math:
each copied row loads its ``block_table[req, j // BLOCK_SIZE]`` entry (int64 row offset = page * stride_block +
(j % BLOCK_SIZE) * stride_slot), rows past the causal end are zero-filled and never dereference the table, so a
tile may span cache blocks and any BLOCK_SIZE works (vLLM picks it per KV-cache group; the Triton backend needs a
multiple of 16, e.g. 64 in our runs). Masks: causal + window on every tile, as the lab kernel. Not ported: split-KV
(``_sk2``), the ``tl_*`` TMA variants (TMA descriptors need contiguous K/V), ``gl_m64_n16_w4x2_kw8`` (failed the
bench numerics) and ``gl_m128_n32_w8x1_kw8`` (over shared memory); naming them raises. Load-time check (per
process and layer shape: variant, head_dim, group, KV heads, window, block size, dtype, device; outside stream
capture): the kernel runs a small paged mixed batch (a decode prefix, a fresh chunk, a chunk with context past
the window, shuffled cache blocks) and must match ``paged_attention_torch`` (fp32) within atol 3e-2 + rtol 2e-2
without touching rows outside its requests. Any failure - Gluon missing, compile error, mismatch, a later launch
error - is logged once and that layer shape falls back to the v1 bench winner (``V1_FALLBACK``), or to upstream if
that does not fit.

Risks / unverified (CPU-only authoring; nothing here ran on a GPU): kernel correctness on sm_120 (the bench checks
the contiguous-KV kernel; the paged gather is new), speed of the per-token block-table gather vs contiguous loads,
register pressure of the chosen variants, Triton JIT on first prefill per (variant, block size) (no warm-up; the
PIECEWISE capture's eager attention usually triggers it), and the decode prefix newly taking the 3D split-K path in
mixed batches (same math, different reduction order). v2 (authored without a GPU): Gluon API drift (written
against the lab kernel's Triton 3.8 calls; a compile error only disables v2), cp.async vectorisation of the
gathered rows (needs the compiler to prove 16 B alignment of page * stride_block; else slower, still correct), the
synchronous block-table load in front of each tile's cp.async, and an asynchronous device fault (not an exception)
in the check would not be recoverable.

v4 (names ``v4:cs_*``, kernels/prefill_attn_v4.py; its kernel ``_g4_pfa_v4_fwd`` is a verbatim copy, checked by the
tests): K/V tiles streamed as [BLOCK_N, CD] column chunks through one multi-stage cp.async ring, O as column-chunk
accumulators, BLOCK_M up to 64 for the global layer; paged rows resolved once per tile. Requires K and V caches with
identical strides (vLLM's split views). Selected only by ``G4_PREFILL_ATTN_GLOBAL`` / ``_SLIDING`` = ``v4:<name>``;
same load-time paged check, falling back to the v2 bench winner, then v1. Authored without a GPU: compile on Triton
3.8 Gluon (static-if accumulator selection, dynamic ring-slot index, shared-memory P store) and speed unverified.

Rest on tva (``G4_PFA_REST_TVA=1``, runtime only: the patched text is unchanged). In a mixed step the rest (the
leading q_len <= RUNTIME_MIN_Q verify / decode requests) otherwise runs unified_attention (3D split-K); with the flag,
``run_prefill`` runs it on tree_spec's packed-head split-K Gluon kernel "tva" with the causal chain mask, exactly as
G4_TVA_CHAIN runs pure chain-verify steps (row i of request r at position seq_r - q_len_r + i; the sliding window is
masked on context tiles, and chain keys are all inside it since window > max q_len), and returns an empty Rest, so
the patched forward's ``g4_rest.num_reqs == 0`` branch returns without unified_attention (tree_attn's overwrite at
that return point is kept). Variant / splits per (layer kind, requests, max q_len): the tree runtime's chain table
and chain partial buffers when it is bound and G4_TVA_CHAIN lists the kind (same G4_TVA_VARIANT_* / G4_TVA_SPLITS_*
overrides), else ``tva_default(kind, "chain", ...)`` with buffers of our own (grown on demand, DIRECT above tva's
workspace cap); min split tokens (applied on the device) G4_TREE_MIN_SPLIT_TOKENS or 128. Mixed steps are eager (a
captured stream already gets upstream above). Falls back to unified_attention (logged once per reason) for: draft
(KV-shared) layers, non-CUDA, a cache dtype other than the BF16/FP16 query dtype (FP8 KV), heads not a multiple of
the KV heads, head_dim not 128/256/512, a window <= G4_PFA_REST_TVA_MAX_Q, rest q_len above that bound (16),
fewer than G4_PFA_REST_TVA_MIN_REQS (4) rest requests, a tree step (G4_TREE_BUDGETS set and the step is not
NOT_TREE: tree_attn rewrites those rows), Gluon / tree_spec unavailable, or a failed tva launch (then for good).
"""

from __future__ import annotations

import logging
import re
import sys
import os
import pathlib
from typing import NamedTuple

NAME = "prefill_attn_g4"
MODULE = "vllm"
RELPATH = "v1/attention/backends/triton_attn.py"  # relative to the vllm package directory
MARKER = "# g4bench:prefill_attn_g4"
ENV = "G4_PREFILL_ATTN"
ENV_GLOBAL = "G4_PREFILL_ATTN_GLOBAL"
ENV_SLIDING = "G4_PREFILL_ATTN_SLIDING"
MIN_Q = 8   # q_len > MIN_Q -> custom kernel; == MAX_3D_QUERY_LEN (requests vLLM's split-K path could take)
# Runtime threshold (D-079): G4_PREFILL_ATTN_MIN_Q raises it (e.g. to 16 with max3d_qlen G4_MAX_3D_QLEN=16 so
# depth-8+ verify rows stay on unified_attention). The text patch keeps MIN_Q (8) as its cheap host prefilter;
# plan() applies RUNTIME_MIN_Q and returns None (upstream) when no request exceeds it.
RUNTIME_MIN_Q = max(MIN_Q, int(os.environ.get("G4_PREFILL_ATTN_MIN_Q") or MIN_Q))
RUNTIME_PATH = str(pathlib.Path(__file__).resolve())
# G4_PFA_REST_TVA=1: the rest of a mixed step (the leading q_len <= RUNTIME_MIN_Q verify / decode requests) runs the
# tree_spec tva kernel (causal chain mask) instead of unified_attention; see run_rest_tva. Read once per process.
ENV_REST_TVA = "G4_PFA_REST_TVA"
ENV_REST_TVA_MIN_REQS = "G4_PFA_REST_TVA_MIN_REQS"   # fewer rest requests -> unified_attention (default 4, as chain)
ENV_REST_TVA_MAX_Q = "G4_PFA_REST_TVA_MAX_Q"         # longer rest q_len -> unified_attention (default 16)
REST_TVA = os.environ.get(ENV_REST_TVA, "").strip() == "1"
REST_TVA_MIN_REQS = max(1, int(os.environ.get(ENV_REST_TVA_MIN_REQS) or 4))
REST_TVA_MAX_Q = max(1, min(128, int(os.environ.get(ENV_REST_TVA_MAX_Q) or 16)))
TREE_RUNTIME_NAME = "g4patch_runtime_tree_spec"      # = tree_spec.RUNTIME_NAME (the patched files' module name)
TREE_RUNTIME_PATH = str(pathlib.Path(__file__).resolve().parent / "tree_spec.py")
LOG2E = 1.4426950408889634

# --------------------------------------------------------------------------------------------------- text patch
LOGGER_ANCHOR = """\
logger = init_logger(__name__)
"""
HELPER_TEMPLATE = """\

{marker} (g4inference-optimization-lab image patch): when {env}=1,
# requests with q_len > {min_q} run a packed-head FlashAttention-2-style Triton prefill kernel;
# the leading q_len <= {min_q} requests keep unified_attention. Unset: upstream.
_G4_PFA_RUNTIME = {runtime!r}
_G4_PFA_MOD = None


def _g4_pfa():
    # The runtime module, or None unless {env}=1 (read once per process; nothing imported).
    global _G4_PFA_MOD
    if _G4_PFA_MOD is None:
        import os

        if os.environ.get("{env}", "").strip() != "1":
            _G4_PFA_MOD = False
        else:
            import importlib.util
            import sys

            name = "g4patch_runtime_{name}"
            mod = sys.modules.get(name)
            if mod is None:
                spec = importlib.util.spec_from_file_location(name, _G4_PFA_RUNTIME)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[name] = mod
                spec.loader.exec_module(mod)
            _G4_PFA_MOD = mod
    return _G4_PFA_MOD or None
"""

FIELD_ANCHOR = """\
    rswa_prefix_lens: torch.Tensor | None = None
    rswa_window: int | None = None
"""
FIELD_ADD = f"""\
    g4_pfa: object | None = None  {MARKER}
"""

BUILD_ANCHOR = """\
            attn_metadata.rswa_window = self.rswa_window

        return attn_metadata
"""
BUILD_NEW = f"""\
            attn_metadata.rswa_window = self.rswa_window

        if common_attn_metadata.max_query_len > {MIN_Q}:  {MARKER}
            g4_pfa = _g4_pfa()
            if g4_pfa is not None:
                attn_metadata.g4_pfa = g4_pfa.plan(common_attn_metadata)
        return attn_metadata
"""

FORWARD_ANCHOR = """\
        mm_prefix_range_tensor = attn_metadata.mm_prefix_range_tensor

        unified_attention(
            q=query[:num_actual_tokens],
"""
FORWARD_NEW = f"""\
        mm_prefix_range_tensor = attn_metadata.mm_prefix_range_tensor

        if attn_metadata.g4_pfa is not None:  {MARKER}
            # Requests with q_len > {MIN_Q}: custom kernel (rows written here). The
            # leading q_len <= {MIN_Q} requests: unified_attention below. None: upstream.
            g4_rest = _g4_pfa().run_prefill(
                self, query, key_cache, value_cache, output, attn_metadata, output_scale
            )
            if g4_rest is not None:
                if g4_rest.num_reqs == 0:
                    return output
                num_actual_tokens = g4_rest.num_tokens
                cu_seqlens_q = cu_seqlens_q[: g4_rest.num_reqs + 1]
                seqused_k = seqused_k[: g4_rest.num_reqs]
                block_table = block_table[: g4_rest.num_reqs]
                max_seqlen_q = g4_rest.max_query_len
                if k_descale is not None:
                    k_descale = k_descale[: g4_rest.num_reqs]
                    v_descale = v_descale[: g4_rest.num_reqs]

        unified_attention(
            q=query[:num_actual_tokens],
"""


def edits(runtime_path: str = RUNTIME_PATH) -> tuple[tuple[str, str], ...]:
    """(anchor, replacement) pairs; anchors occur exactly once in the unpatched file and replacements keep them."""
    helper = HELPER_TEMPLATE.format(marker=MARKER, env=ENV, min_q=MIN_Q, runtime=runtime_path, name=NAME)
    return (
        (LOGGER_ANCHOR, LOGGER_ANCHOR + helper),
        (FIELD_ANCHOR, FIELD_ANCHOR + FIELD_ADD),
        (BUILD_ANCHOR, BUILD_NEW),
        (FORWARD_ANCHOR, FORWARD_NEW),
    )


class PatchError(RuntimeError):
    pass


def patch_text(src: str, runtime_path: str = RUNTIME_PATH) -> tuple[str, bool]:
    """Return (patched source, changed). Idempotent; raises PatchError on any anchor mismatch."""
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


# ------------------------------------------------------------------------------------------------------ runtime
# apply.py loads this file as ``g4patch_<NAME>`` during the image build and only needs patch_text: skip the
# torch/triton imports there. Everywhere else they are optional (CPU tests without torch/triton).
torch = triton = tl = None
gluon = gl = cp = mma_v2 = None
GLUON_ERROR = "not imported"
if __name__ != "g4patch_" + NAME:
    try:
        import torch
    except Exception:  # noqa: BLE001
        torch = None
    try:
        import triton
        import triton.language as tl
    except Exception:  # noqa: BLE001
        triton = tl = None
    if triton is not None:
        try:  # Gluon (Triton >= 3.5); v2 variants fall back to v1 without it
            from triton.experimental import gluon
            from triton.experimental.gluon import language as gl
            from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
            from triton.experimental.gluon.language.nvidia.ampere import mma_v2
            GLUON_ERROR = None
        except Exception as e:  # noqa: BLE001
            gluon = gl = cp = mma_v2 = None
            GLUON_ERROR = repr(e)[:300]

logger = logging.getLogger("vllm.g4patch." + NAME)
_LOGGED: set = set()


def _once(level: int, key, msg: str, *args) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.log(level, msg, *args)


# NamedTuple / plain classes, not dataclasses: apply.py execs this file without registering it in sys.modules.
class Variant(NamedTuple):
    name: str
    block_m: int     # (token, head) rows per program, token-major / head-minor; multiple of the group size
    block_n: int     # KV tokens per tile
    block_d: int     # head-dim chunk for Q K^T (== head_dim with q_in_regs)
    block_dv: int    # output/V head-dim columns per program
    num_warps: int
    num_stages: int
    q_in_regs: bool  # load the program's whole Q tile once (needs block_d == head_dim)


def _v(name, bm, bn, bd, bdv, w, s, qr):
    return Variant(name, bm, bn, bd, bdv, w, s, qr)


# Same tables as kernels/prefill_attn.py (keep in sync; the bench names the winners).
GLOBAL_VARIANTS = {v.name: v for v in [
    _v("m32_dv512_n32_q", 32, 32, 512, 512, 8, 1, True),
    _v("m32_dv512_n16_q", 32, 16, 512, 512, 4, 2, True),
    _v("m64_dv512_n32_d64", 64, 32, 64, 512, 8, 2, False),
    _v("m64_dv512_n32_d64_w16", 64, 32, 64, 512, 16, 2, False),
    _v("m64_dv256_n32_q", 64, 32, 512, 256, 8, 1, True),
    _v("m64_dv256_n64_d64", 64, 64, 64, 256, 8, 2, False),
    _v("m128_dv128_n64_d64", 128, 64, 64, 128, 8, 2, False),
    _v("m128_dv256_n32_d64_w16", 128, 32, 64, 256, 16, 2, False),
    _v("m16_dv512_n32_q", 16, 32, 512, 512, 4, 1, True),
]}
SLIDING_VARIANTS = {v.name: v for v in [
    _v("m64_dv256_n32_q", 64, 32, 256, 256, 8, 1, True),
    _v("m64_dv256_n32_q_s2", 64, 32, 256, 256, 8, 2, True),
    _v("m64_dv256_n64_d64", 64, 64, 64, 256, 8, 2, False),
    _v("m128_dv256_n32_d64_w16", 128, 32, 64, 256, 16, 2, False),
    _v("m128_dv256_n32_d64", 128, 32, 64, 256, 8, 2, False),
    _v("m128_dv128_n64_d64", 128, 64, 64, 128, 8, 2, False),
    _v("m32_dv256_n64_q", 32, 64, 256, 256, 4, 1, True),
]}
DEFAULT_GLOBAL = "m64_dv256_n32_q"      # placeholder until the bench
DEFAULT_SLIDING = "m64_dv256_n32_q_s2"  # placeholder until the bench
# v1 bench winners (kernels/prefill_attn_bench.py): where a v2 variant falls back to when it cannot run.
V1_FALLBACK = {"global": "m64_dv512_n32_d64", "sliding": "m64_dv256_n64_d64"}

V2_PREFIX = "v2:"
SMEM_LIMIT = 101376  # sm_120 max dynamic shared memory per block (99 KB)


class V2Variant(NamedTuple):
    name: str        # "v2:" + the kernel lab name
    block_m: int     # (token, head) rows per program == 16 * wm
    block_n: int     # KV tokens per tile
    block_d: int     # Q/K/V shared-memory slice width (cp.async / ldmatrix)
    wm: int          # warp grid rows
    wn: int          # warp grid columns (split of the KV tile in S and of head_dim in O)
    kv_shared: bool  # K and V share one tile buffer
    kw_qk: int       # DotOperand k_width for Q/K
    kw_pv: int       # DotOperand k_width for P/V
    stages: int = 1  # v3 only: K/V shared-memory ring depth (1 = v2's single buffers)


def _gl(name, bm, bn, bd, wm, wn, kvs=False, kw_qk=8, kw_pv=2):
    return V2Variant(V2_PREFIX + name, bm, bn, bd, wm, wn, kvs, kw_qk, kw_pv)


# v3 (names ``v3:g3_*``): the v2 kernel with an S-deep K/V cp.async ring (``_g4_pfa_gl3_fwd``) and the causal/window
# mask applied only on tiles that need it (diagonal, window edge, tail). Bench: kernels/prefill_attn_v3_bench.py.
V3_PREFIX = "v3:"


def _g3(name, bm, bn, bd, wm, wn, stages, kw_qk=8, kw_pv=2):
    return V2Variant(V3_PREFIX + name, bm, bn, bd, wm, wn, False, kw_qk, kw_pv, stages)


V3_GLOBAL_VARIANTS = {v.name: v for v in [
    _g3("g3_m32_n32_w2x2_s1", 32, 32, 64, 2, 2, 1),     # v2 winner's shape + mask skip (96K)
    _g3("g3_m32_n16_w2x2_s2", 32, 16, 64, 2, 2, 2),     # Q 32K + 2 x (K 16K + V 16K) = 96K
    _g3("g3_m32_n16_w2x2_s1", 32, 16, 64, 2, 2, 1),     # 64K
    _g3("g3_m64_n16_w4x2_s1", 64, 16, 128, 4, 2, 1),    # 96K, 8 warps
    _g3("g3_m32_n32_w2x4_s1", 32, 32, 64, 2, 4, 1),     # 8 warps, 64 acc regs/thread
    _g3("g3_m16_n32_w1x4_s1", 16, 32, 64, 1, 4, 1),     # one token: Q 16K + 64K
    _g3("g3_m16_n16_w1x2_s2", 16, 16, 64, 1, 2, 2),     # Q 16K + 64K
]}
V3_SLIDING_VARIANTS = {v.name: v for v in [
    _g3("g3_m64_n32_w4x1_s1", 64, 32, 64, 4, 1, 1),     # v2 winner's shape + mask skip (64K)
    _g3("g3_m64_n32_w4x1_s2", 64, 32, 64, 4, 1, 2),     # 96K
    _g3("g3_m64_n16_w4x1_s2", 64, 16, 64, 4, 1, 2),     # 64K
    _g3("g3_m64_n16_w4x1_s3", 64, 16, 64, 4, 1, 3),     # 80K
    _g3("g3_m64_n16_w4x1_s1", 64, 16, 64, 4, 1, 1),     # 48K: 2 CTAs / SM
    _g3("g3_m32_n32_w2x1_s1", 32, 32, 64, 2, 1, 1),     # 48K: 2 CTAs / SM
    _g3("g3_m32_n32_w2x1_s2", 32, 32, 64, 2, 1, 2),     # 80K
    _g3("g3_m128_n16_w8x1_s2", 128, 16, 128, 8, 1, 2),  # 96K, 8 warps
    _g3("g3_m64_n32_w4x2_s1", 64, 32, 64, 4, 2, 1),     # 8 warps, head_dim split
]}


# Same _gl(...) literals as kernels/prefill_attn_v2.py (keep in sync), minus V2_EXCLUDED.
V2_GLOBAL_VARIANTS = {v.name: v for v in [
    _gl("gl_m64_n16_w4x2", 64, 16, 128, 4, 2),
    _gl("gl_m64_n16_w4x2_kvs", 64, 16, 128, 4, 2, kvs=True),
    _gl("gl_m32_n32_w2x4", 32, 32, 64, 2, 4),
    _gl("gl_m32_n32_w2x2", 32, 32, 64, 2, 2),                # bench winner: 190.8 TFLOPS (8K chunk)
]}
V2_SLIDING_VARIANTS = {v.name: v for v in [
    _gl("gl_m128_n32_w8x1", 128, 32, 64, 8, 1),
    _gl("gl_m128_n64_w8x1_kvs", 128, 64, 64, 8, 1, kvs=True),
    _gl("gl_m64_n64_w4x1", 64, 64, 64, 4, 1),
    _gl("gl_m64_n32_w4x1", 64, 32, 64, 4, 1),                # bench winner: 190.9 TFLOPS (8K chunk)
    _gl("gl_m64_n32_w4x1_kvs", 64, 32, 64, 4, 1, kvs=True),  # 48K smem -> 2 CTAs / SM; paged bench 1.12x the above
]}
V2_EXCLUDED = {
    "gl_m64_n16_w4x2_kw8": "failed the v2 bench numerics (max_abs 8.4)",
    "gl_m128_n32_w8x1_kw8": "exceeds sm_120 shared memory",
    "gl_m64_n16_w4x2_sk2": "split-KV is not ported to the paged path",
    "gl_m128_n32_w8x1_sk2": "split-KV is not ported to the paged path",
}

# v4 (names ``v4:cs_*``, kernels/prefill_attn_v4.py): K/V streamed through one shared-memory ring of [BLOCK_N, CD]
# column chunks (K chunks for QK, then V chunks for PV, copies STAGES - 1 chunks ahead across the K/V boundary and
# across tiles), O kept as D / CD column-chunk accumulators, so BLOCK_M 64 (4 tokens of the 16-head global group)
# fits next to whole-row Q in 99 KB. Bench: kernels/prefill_attn_v4_bench.py. Same plan / work table / grid / masks
# as v2 and the same load-time paged check; a failed v4 variant falls back to the v2 bench winner, then v1.
V4_PREFIX = "v4:"


class V4Variant(NamedTuple):
    name: str        # "v4:" + the kernel lab name
    block_m: int     # (token, head) rows per program == 16 * wm
    block_n: int     # KV tokens per tile
    chunk: int       # CD: head-dim columns per ring chunk
    wm: int          # warp grid rows
    wn: int          # warp grid columns
    stages: int      # ring slots (copy lookahead stages - 1)
    kw_qk: int = 8   # DotOperand k_width for Q/K
    kw_pv: int = 2   # DotOperand k_width for P/V


def _cs(name, bm, bn, cd, wm, wn, stages):
    return V4Variant(V4_PREFIX + name, bm, bn, cd, wm, wn, stages)


# Same _cs(...) literals as kernels/prefill_attn_v4.py (keep in sync; tests compare them).
V4_GLOBAL_VARIANTS = {v.name: v for v in [
    _cs("cs_m64_n64_c64_w4x2_s2", 64, 64, 64, 4, 2, 2),
    _cs("cs_m64_n64_c64_w4x2_s3", 64, 64, 64, 4, 2, 3),
    _cs("cs_m64_n32_c64_w4x2_s4", 64, 32, 64, 4, 2, 4),
    _cs("cs_m64_n32_c64_w4x2_s6", 64, 32, 64, 4, 2, 6),
    _cs("cs_m64_n32_c128_w4x2_s3", 64, 32, 128, 4, 2, 3),
    _cs("cs_m64_n64_c64_w4x4_s2", 64, 64, 64, 4, 4, 2),
    _cs("cs_m32_n64_c64_w2x2_s4", 32, 64, 64, 2, 2, 4),
    _cs("cs_m32_n32_c64_w2x2_s2", 32, 32, 64, 2, 2, 2),
    _cs("cs_m32_n32_c64_w2x2_s4", 32, 32, 64, 2, 2, 4),
]}
V4_SLIDING_VARIANTS = {v.name: v for v in [
    _cs("cs_m64_n64_c64_w4x1_s4", 64, 64, 64, 4, 1, 4),
    _cs("cs_m64_n64_c64_w4x1_s2", 64, 64, 64, 4, 1, 2),
    _cs("cs_m64_n32_c64_w4x1_s4", 64, 32, 64, 4, 1, 4),
    _cs("cs_m128_n32_c64_w8x1_s4", 128, 32, 64, 8, 1, 4),
    _cs("cs_m128_n64_c64_w8x1_s2", 128, 64, 64, 8, 1, 2),
]}
V4_SMEM_MARGIN = 1024  # compiler scratch (cross-warp row max / sum when wn > 1)


def is_v2(v) -> bool:
    """A Gluon variant (v2, v3 or v4: the Gluon launch path, load-time check and fallback)."""
    return v.name.startswith((V2_PREFIX, V3_PREFIX, V4_PREFIX))


def is_v3(v) -> bool:
    return v.name.startswith(V3_PREFIX)


def is_v4(v) -> bool:
    return v.name.startswith(V4_PREFIX)


# where a v3 variant falls back to first (the v2 bench winners), before the v1 fallback
V2_FALLBACK = {"global": V2_PREFIX + "gl_m32_n32_w2x2", "sliding": V2_PREFIX + "gl_m64_n32_w4x1"}


def requested(environ=None) -> bool:
    return (os.environ if environ is None else environ).get(ENV, "").strip() == "1"


def variant_for(window: int, environ=None):
    """The configured variant (v1 ``Variant`` or ``V2Variant``) for a global (window 0) or sliding layer; unknown or
    excluded names raise."""
    env = os.environ if environ is None else environ
    sliding = window > 0
    key = ENV_SLIDING if sliding else ENV_GLOBAL
    name = env.get(key, "").strip() or (DEFAULT_SLIDING if sliding else DEFAULT_GLOBAL)
    if name.startswith(V2_PREFIX):
        table = V2_SLIDING_VARIANTS if sliding else V2_GLOBAL_VARIANTS
        base = name[len(V2_PREFIX):]
        if base in V2_EXCLUDED:
            raise ValueError(f"{NAME}: {key}={name!r} is not selectable: {V2_EXCLUDED[base]}")
        if base.startswith("tl_"):
            raise ValueError(f"{NAME}: {key}={name!r}: v2 tl_* variants use TMA descriptors over contiguous K/V and "
                             "are not available on vLLM's paged cache; use a v2:gl_* or a v1 variant")
    elif name.startswith(V3_PREFIX):
        table = V3_SLIDING_VARIANTS if sliding else V3_GLOBAL_VARIANTS
    elif name.startswith(V4_PREFIX):
        table = V4_SLIDING_VARIANTS if sliding else V4_GLOBAL_VARIANTS
    else:
        table = SLIDING_VARIANTS if sliding else GLOBAL_VARIANTS
    if name not in table:
        known = list(SLIDING_VARIANTS if sliding else GLOBAL_VARIANTS) + list(
            V2_SLIDING_VARIANTS if sliding else V2_GLOBAL_VARIANTS) + list(
            V3_SLIDING_VARIANTS if sliding else V3_GLOBAL_VARIANTS) + list(
            V4_SLIDING_VARIANTS if sliding else V4_GLOBAL_VARIANTS)
        raise ValueError(f"{NAME}: {key}={name!r} is not a variant; known: {', '.join(known)}")
    return table[name]


def fallback_for(window: int) -> Variant:
    """The v1 variant a v2 variant falls back to."""
    return SLIDING_VARIANTS[V1_FALLBACK["sliding"]] if window > 0 else GLOBAL_VARIANTS[V1_FALLBACK["global"]]


def gluon_fallback_for(v, window: int):
    """A failed v3 / v4 variant falls back to the v2 bench winner (checked in turn), a failed v2 variant to v1."""
    if is_v3(v) or is_v4(v):
        sliding = window > 0
        return (V2_SLIDING_VARIANTS if sliding else V2_GLOBAL_VARIANTS)[V2_FALLBACK["sliding" if sliding else "global"]]
    return fallback_for(window)


def v2_smem_bytes(v: V2Variant, head_dim: int, elt: int = 2) -> int:
    """Explicit shared-memory buffers of a v2/v3 variant (Q + stages x (K + V), + the P exchange tile when wn > 1)."""
    kv = v.block_n * head_dim * elt * (1 if v.kv_shared else 2) * max(int(v.stages), 1)
    p_x = v.block_m * v.block_n * elt if v.wn > 1 else 0
    return v.block_m * head_dim * elt + kv + p_x


def v4_smem_bytes(v: V4Variant, head_dim: int, elt: int = 2) -> int:
    """Explicit shared-memory buffers of a v4 variant: Q tile + ring + the P exchange tile (wn > 1)."""
    p_x = v.block_m * v.block_n * elt if v.wn > 1 else 0
    return v.block_m * head_dim * elt + v.stages * v.block_n * v.chunk * elt + p_x


def v4_fit_error(v: V4Variant, head_dim: int, group: int) -> str | None:
    """None if v4 variant ``v`` can run this layer shape, else why not (same rules as kernels/prefill_attn_v4.py
    ``fit_error``)."""
    if head_dim <= 0 or head_dim & (head_dim - 1):
        return f"head_dim {head_dim} not a power of two"
    if v.chunk <= 0 or head_dim % v.chunk:
        return f"chunk {v.chunk} does not divide head_dim {head_dim}"
    nc = head_dim // v.chunk
    if nc not in (2, 4, 8):
        return f"{nc} head-dim chunks (supported: 2, 4, 8 accumulators)"
    if v.block_m != 16 * v.wm:
        return "block_m must be 16 * wm"
    if group <= 0 or v.block_m % group:
        return f"block_m {v.block_m} not a multiple of the group size {group}"
    if v.block_n % 16 or v.block_n % (8 * v.wn) or v.chunk % (8 * v.wn) or v.chunk % 32:
        return "block_n / chunk not multiples of the MMA tile for this warp grid"
    if v.chunk // 8 > 32:
        return "chunk > 256"
    rows = (32 // (v.chunk // 8)) * v.wm * v.wn
    if rows > v.block_n or rows > v.block_m:
        return f"cp.async layout covers {rows} rows > the tile (block_n {v.block_n}, block_m {v.block_m})"
    if not 2 <= v.stages <= 2 * nc:
        return f"stages {v.stages} outside [2, {2 * nc}]"
    need = v4_smem_bytes(v, head_dim) + V4_SMEM_MARGIN
    if need > SMEM_LIMIT:
        return f"needs >= {need} B shared memory > {SMEM_LIMIT}"
    return None


def v4_launch_meta(v: V4Variant, head_dim: int) -> dict:
    """Constexpr launch parameters of ``_g4_pfa_v4_fwd`` (kernels/prefill_attn_v4.py ``launch_meta``)."""
    nc = head_dim // v.chunk
    tpc = min(32, v.chunk // 8)
    p_row = v.block_n * 2
    p_pp = 1 if p_row >= 128 else 128 // p_row
    return dict(BLOCK_M=v.block_m, BLOCK_N=v.block_n, CD=v.chunk, NC=nc, STAGES=v.stages,
                STATIC_SLOTS=(2 * nc) % v.stages == 0, WM=v.wm, WN=v.wn, NW=v.wm * v.wn, TPR=32 // tpc, TPC=tpc,
                KW_QK=v.kw_qk, KW_PV=v.kw_pv, P_PP=p_pp, P_MP=8 // p_pp, num_warps=v.wm * v.wn)


def variant_fits(v, head_dim: int, group: int) -> bool:
    if is_v4(v):
        return v4_fit_error(v, head_dim, group) is None
    if (head_dim & (head_dim - 1)) != 0 or v.block_m % group != 0 or head_dim % v.block_d != 0:
        return False
    if is_v2(v):
        tpc = min(32, v.block_d // 8)
        return (v.block_m == 16 * v.wm and v.block_n % (8 * v.wn) == 0 and head_dim % (8 * v.wn) == 0
                and v.block_d % 16 == 0 and v.block_n % 16 == 0 and (32 // tpc) * v.wm * v.wn <= v.block_n
                and v2_smem_bytes(v, head_dim) <= SMEM_LIMIT)
    return head_dim % v.block_dv == 0 and ((not v.q_in_regs) or v.block_d == head_dim)


# ----------------------------------------------------------------------------------------------------- the plan
class Rest(NamedTuple):
    """The leading requests (q_len <= MIN_Q) that keep vLLM's kernel."""
    num_reqs: int
    num_tokens: int
    max_query_len: int


class Plan:
    """One step's split (host values only), shared by every layer of the attention group."""

    def __init__(self, num_actual_tokens: int, max_query_len: int, rest: Rest, pf_reqs: tuple, pf_qlen: tuple,
                 pf_q0: tuple):
        self.num_actual_tokens = num_actual_tokens
        self.max_query_len = max_query_len
        self.rest = rest
        self.pf_reqs = pf_reqs      # batch indices of the q_len > MIN_Q requests
        self.pf_qlen = pf_qlen      # their q_len
        self.pf_q0 = pf_q0          # their first token row
        self.tables: dict = {}      # (G, BLOCK_M, device) -> (work table, n_work)
        self.tail_t = 0             # > 0 (last_layer_tail): requests of more rows than this keep their last row only
        self._tail = None

    def tail(self, min_t: int = 128) -> "Plan":
        """The same step with only the last row block of every prompt (last_layer_tail, D-159)."""
        if self._tail is None:
            t = Plan(self.num_actual_tokens, self.max_query_len, self.rest, self.pf_reqs, self.pf_qlen, self.pf_q0)
            t.tail_t = min_t
            self._tail = t
        return self._tail

    def __repr__(self) -> str:
        return f"Plan(rest={self.rest}, pf_reqs={self.pf_reqs}, pf_qlen={self.pf_qlen})"

    def work(self, group: int, block_m: int, device):
        """Work items (request, row block) for this layer shape, latest row block first; one H2D copy per step
        and shape (pinned, non_blocking)."""
        key = (group, block_m, str(device))
        hit = self.tables.get(key)
        if hit is None:
            items = []
            for req, T in zip(self.pf_reqs, self.pf_qlen):
                n_mb = -(-T * group // block_m)
                mb0 = (T - 1) * group // block_m if 0 < self.tail_t < T else 0
                items.extend((mb * block_m // group, req, mb) for mb in range(mb0, n_mb))
            items.sort(key=lambda x: -x[0])
            flat = [v for _, req, mb in items for v in (req, mb)]
            cpu = torch.tensor(flat, dtype=torch.int32)
            if torch.device(device).type == "cuda":
                cpu = cpu.pin_memory()
                hit = (cpu.to(device, non_blocking=True), len(items))
            else:
                hit = (cpu, len(items))
            self.tables[key] = hit
        return hit


def plan_from_query_start_loc(qsl, num_reqs: int, num_actual_tokens: int, max_query_len: int) -> Plan | None:
    """Host-only split of a batch (``qsl`` = query_start_loc_cpu values). None: no q_len > MIN_Q request, or a
    q_len 1..MIN_Q request after one (not the Model Runner V2 order) -> upstream for the whole batch."""
    q = [int(x) for x in qsl[: num_reqs + 1]]
    qlen = [q[i + 1] - q[i] for i in range(num_reqs)]
    pf = [i for i in range(num_reqs) if qlen[i] > RUNTIME_MIN_Q]
    if not pf:
        return None
    first = pf[0]
    if any(0 < qlen[i] <= RUNTIME_MIN_Q for i in range(first, num_reqs)):
        _once(logging.WARNING, "unordered", "%s: decode request after a prefill in the batch; upstream attention for "
              "such batches", NAME)
        return None
    rest_tokens = q[first] - q[0]
    rest = Rest(num_reqs=first if rest_tokens > 0 else 0, num_tokens=rest_tokens,
                max_query_len=max(qlen[:first], default=0))
    return Plan(num_actual_tokens=int(num_actual_tokens), max_query_len=int(max_query_len), rest=rest,
                pf_reqs=tuple(pf), pf_qlen=tuple(qlen[i] for i in pf), pf_q0=tuple(q[i] for i in pf))


def plan(common_attn_metadata) -> Plan | None:
    """Called from the patched ``TritonAttentionMetadataBuilder.build`` when max_query_len > MIN_Q."""
    cm = common_attn_metadata
    return plan_from_query_start_loc(cm.query_start_loc_cpu.tolist(), cm.num_reqs, cm.num_actual_tokens,
                                     cm.max_query_len)


# ---------------------------------------------------------------------------------------------------- dispatch
def _static_check(impl, query, key_cache, output_scale) -> None:
    bad = []
    if key_cache.dtype != query.dtype or query.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        bad.append(f"KV cache {key_cache.dtype} / query {query.dtype} (quantized KV not supported)")
    if getattr(impl, "_is_per_token_head_quant", False):
        bad.append("per-token-head quantized KV")
    if getattr(impl, "alibi_slopes", None) is not None:
        bad.append("alibi")
    if getattr(impl, "sinks", None) is not None:
        bad.append("sinks")
    if getattr(impl, "logits_soft_cap", 0):
        bad.append(f"logit soft-cap {impl.logits_soft_cap}")
    if getattr(impl, "chunk_lookback", -1) != -1:
        bad.append("chunked local attention")
    if output_scale is not None:
        bad.append("fused output quantization")
    if getattr(impl, "use_td", False):
        bad.append("tensor descriptors")
    if bad:
        raise RuntimeError(f"{NAME}: {ENV}=1 but this attention layer uses " + ", ".join(bad))


def _window(impl) -> int:
    sw = getattr(impl, "sliding_window", (-1, -1))
    return int(sw[0]) + 1 if sw[0] >= 0 else 0


def _gpu_path(query) -> bool:
    """Triton/Gluon kernels (else the torch reference path; CPU tests)."""
    return query.is_cuda and triton is not None


def run_prefill(impl, query, key_cache, value_cache, output, attn_metadata, output_scale=None) -> Rest | None:
    """Patched-forward hook: write the plan's prefill rows of ``output`` and return the leading requests vLLM's kernel
    still has to run, or None (upstream for this layer and batch; nothing written)."""
    p = attn_metadata.g4_pfa
    if query.is_cuda and torch.cuda.is_current_stream_capturing():
        _once(logging.INFO, "capture", "%s: stream capture in progress; upstream attention inside captured graphs",
              NAME)
        return None
    if p.num_actual_tokens != attn_metadata.num_actual_tokens or p.max_query_len != attn_metadata.max_query_len:
        _once(logging.WARNING, "stale", "%s: metadata lengths differ from the plan; upstream for such batches", NAME)
        return None
    if not isinstance(attn_metadata.causal, bool) or not attn_metadata.causal:
        _once(logging.WARNING, "causal", "%s: non-causal / per-sequence causal batch; upstream", NAME)
        return None
    if attn_metadata.mm_prefix_range_tensor is not None or attn_metadata.rswa_prefix_lens is not None:
        _once(logging.INFO, "mm", "%s: multimodal prefix ranges or R-SWA in the batch; upstream for such batches",
              NAME)
        return None
    _static_check(impl, query, key_cache, output_scale)
    window = _window(impl)
    head_dim = query.shape[2]
    num_heads, num_kv = query.shape[1], key_cache.shape[2]
    group = num_heads // num_kv
    v = variant_for(window)
    on_gpu = _gpu_path(query)
    key = None
    for _ in range(2):  # v3 -> v2 bench winner -> v1
        if not (num_heads % num_kv == 0 and is_v2(v) and on_gpu):
            break
        key = v2_key(v, head_dim, group, num_kv, window, int(value_cache.shape[1]), query)
        fits = variant_fits(v, head_dim, group)
        if not fits:
            _v2_fail(key, "does not fit this layer shape")
        if fits and v2_usable(key, lambda v=v: v2_self_check(v, num_heads, num_kv, head_dim, window,
                                                               int(value_cache.shape[1]), query.dtype,
                                                               query.device, impl.scale)):
            break
        v = gluon_fallback_for(v, window)
    if num_heads % num_kv or not variant_fits(v, head_dim, group):
        _once(logging.WARNING, ("fit", head_dim, group, v.name), "%s: variant %s does not fit head_dim %d, %d q heads "
              "per KV head; upstream for this layer shape", NAME, v.name, head_dim, group)
        return None
    _once(logging.INFO, ("on", head_dim, group, window, v.name), "%s: prefill rows -> packed kernel %s (head_dim %d, "
          "%d q heads per KV head, window %d)", NAME, v.name, head_dim, group, window)
    if getattr(impl, "_g4_tail", False):  # last_layer_tail: the other rows of this layer have no reader
        llt = sys.modules.get("g4patch_runtime_last_layer_tail")
        if llt is not None and llt.armed():
            p = p.tail(llt.MIN_T)
    args = (p, query, key_cache, value_cache, output, attn_metadata.block_table, attn_metadata.query_start_loc,
            attn_metadata.seq_lens, impl.scale, window)
    if on_gpu:
        done = False
        if is_v2(v):
            try:
                prefill_gluon(*args, v)
                done = True
            except Exception as e:  # noqa: BLE001 - e.g. a recompile for other strides failing; nothing was written
                _v2_fail(key, f"launch failed: {type(e).__name__}: {e}"[:300])
                v = fallback_for(window)  # straight to v1: no load-time check runs inside a step
                if not variant_fits(v, head_dim, group):
                    return None
        if not done:
            prefill_triton(*args, v)
    else:
        prefill_torch(p, query, key_cache, value_cache, output, attn_metadata.block_table,
                      attn_metadata.seq_lens, impl.scale, window)
    if p.rest.num_reqs and REST_TVA and run_rest_tva(impl, query, key_cache, value_cache, output, attn_metadata,
                                                     p.rest, window):
        return NO_REST  # the rest's rows are written too: the patched forward skips unified_attention
    return p.rest


# ----------------------------------------------------------------------------------- the rest on tva (G4_PFA_REST_TVA)
NO_REST = Rest(num_reqs=0, num_tokens=0, max_query_len=0)
_REST_OFF: dict = {}   # (kind, head_dim, group, dtype, device) -> why tva cannot run that layer shape's rest
_REST_WS: dict = {}    # (kind, device) -> flat fp32 / int32 tva partial buffers (own path: no tree_spec chain buffers)
_REST_CFG: dict = {}   # (kind, requests, max q_len, group, KV heads) -> (TVA_VARIANTS tuple, splits), own path


def _tree_spec():
    """The tree_spec runtime module (tva kernel, ``tva_default``, the chain path's buffers): the instance the patched
    files already loaded (``g4patch_runtime_tree_spec``), else loaded by path from this directory under that name
    (one module copy -> one Gluon compile cache). None if it cannot load."""
    mod = sys.modules.get(TREE_RUNTIME_NAME)
    if mod is None:
        import importlib.util

        try:
            spec = importlib.util.spec_from_file_location(TREE_RUNTIME_NAME, TREE_RUNTIME_PATH)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[TREE_RUNTIME_NAME] = mod
            spec.loader.exec_module(mod)
        except Exception as e:  # noqa: BLE001
            sys.modules.pop(TREE_RUNTIME_NAME, None)
            _once(logging.WARNING, "rest_ts", "%s: %s=1 but tree_spec (tva kernel) failed to load (%s); rest of "
                  "mixed steps stays on unified_attention", NAME, ENV_REST_TVA, f"{type(e).__name__}: {e}"[:200])
            return None
    return mod


def rest_tva_skip(impl, query, key_cache, rest: Rest, window: int, environ=None) -> str | None:
    """None if the rest (leading q_len <= RUNTIME_MIN_Q requests of a mixed step) can run on tva with the causal chain
    mask, else why not (-> unified_attention). Host values only."""
    env = os.environ if environ is None else environ
    if getattr(impl, "kv_sharing_target_layer_name", None):
        return "draft (KV-shared) layer"
    if not query.is_cuda:
        return "not on CUDA"
    if key_cache.dtype != query.dtype or query.dtype not in (torch.bfloat16, torch.float16):
        return f"KV cache {key_cache.dtype} / query {query.dtype} (tva needs a BF16/FP16 cache)"
    if getattr(impl, "_is_per_token_head_quant", False):
        return "per-token-head quantized KV"
    num_heads, head_dim, num_kv = query.shape[1], query.shape[2], key_cache.shape[2]
    if num_kv <= 0 or num_heads % num_kv:
        return f"{num_heads} q heads not a multiple of {num_kv} KV heads"
    if head_dim not in (128, 256, 512) or key_cache.shape[-1] != head_dim:
        return f"head_dim {head_dim} (tva: 128 / 256 / 512)"
    sw = getattr(impl, "sliding_window", None)
    if sw is not None and sw[1] not in (0, -1):
        return f"sliding window {sw} with a right edge"
    if 0 < window <= REST_TVA_MAX_Q:  # tva masks the window on context tiles only: chain keys must all be visible
        return f"window {window} <= {REST_TVA_MAX_Q}"
    if not 1 <= rest.max_query_len <= REST_TVA_MAX_Q:
        return f"q_len {rest.max_query_len} outside [1, {REST_TVA_MAX_Q}]"
    if rest.num_reqs < REST_TVA_MIN_REQS:
        return f"{rest.num_reqs} requests < {REST_TVA_MIN_REQS}"
    if env.get("G4_TREE_BUDGETS", "").strip():
        ts = sys.modules.get(TREE_RUNTIME_NAME)
        rt = ts._RT[0] if ts is not None and getattr(ts, "_RT", None) else None
        if rt is None or not rt.bound or rt.step is not ts.NOT_TREE:
            return "tree step (tree_attn rewrites the rest) or tree runtime not bound"
    return None


def _tva_fits(var: tuple, head_dim: int) -> bool:
    """tree_ctx_attn.fit_error's rules for a TVA_VARIANTS tuple (block_m, block_n, chunk, wm, wn, stages)."""
    bm, bn, cd, wm, wn, stages = var
    if cd <= 0 or head_dim % cd or head_dim // cd not in (2, 4, 8) or bm != 16 * wm:
        return False
    if bn % 16 or bn % (8 * wn) or cd % (8 * wn) or cd % 32 or (32 // (cd // 8)) * wm * wn > min(bn, bm):
        return False
    smem = bm * head_dim * 2 + stages * bn * cd * 2 + (bm * bn * 2 if wn > 1 else 0) + 1024
    return 2 <= stages <= 2 * (head_dim // cd) and smem <= SMEM_LIMIT


def _rest_workspace(ts, kind, R, max_q, group, kvh, head_dim, var, sp, device):
    """Own tva partial buffers (grown on demand; eager mixed steps only), or None -> DIRECT."""
    rp = ts.rows_padded(max_q, group, var[0])
    bh = R * kvh
    n_acc, n_ml, n_cnt = bh * sp * rp * head_dim, bh * sp * rp, bh * -(-max_q * group // var[0])
    if n_acc > ts.TVA_WS_CAP_FLOATS:
        return None
    key = (kind, str(device))
    w = _REST_WS.get(key)
    if w is None or n_acc > w[0].numel() or n_ml > w[1].numel() or n_cnt > w[3].numel():
        old = (0, 0, 0) if w is None else (w[0].numel(), w[1].numel(), w[3].numel())
        n_acc, n_ml, n_cnt = max(n_acc, old[0]), max(n_ml, old[1]), max(n_cnt, old[2])
        w = (torch.empty(n_acc, dtype=torch.float32, device=device), torch.empty(n_ml, dtype=torch.float32,
             device=device), torch.empty(n_ml, dtype=torch.float32, device=device),
             torch.zeros(n_cnt, dtype=torch.int32, device=device))   # the kernel leaves counters at zero
        _REST_WS[key] = w
        n_acc, n_ml = bh * sp * rp * head_dim, bh * sp * rp
    return (w[0][:n_acc].view(bh, sp, rp, head_dim), w[1][:n_ml].view(bh, sp, rp), w[2][:n_ml].view(bh, sp, rp),
            w[3])


def run_rest_tva(impl, query, key_cache, value_cache, output, attn_metadata, rest: Rest, window: int) -> bool:
    """G4_PFA_REST_TVA=1: run the rest of a mixed step (its leading verify / decode requests, q_len <= 16) on the
    tree_spec tva kernel with the causal chain mask, as pure chain-verify steps do (G4_TVA_CHAIN), instead of
    unified_attention. True: the rest's rows of ``output`` are written. False: nothing written, caller runs upstream.

    Variant / splits: the tree runtime's ``_tva_shape`` (chain mode, G4_TVA_VARIANT_* / G4_TVA_SPLITS_* overrides)
    and its chain partial buffers when G4_TVA_CHAIN covers this layer kind, else ``tva_default(kind, "chain", ...)``
    with buffers of our own; min split tokens (device side) = G4_TREE_MIN_SPLIT_TOKENS or 128. Eager only (the
    caller already declines inside stream capture)."""
    why = rest_tva_skip(impl, query, key_cache, rest, window)
    num_heads, head_dim, kvh = query.shape[1], query.shape[2], key_cache.shape[2]
    group = num_heads // max(kvh, 1)
    kind = "sliding" if window else "global"
    if why is not None:
        _once(logging.INFO, ("rest_skip", kind, re.sub(r"\d+", "#", why)), "%s: mixed-step rest on "
              "unified_attention (%s layer: %s)", NAME, kind, why)
        return False
    skey = (kind, head_dim, group, str(query.dtype), str(query.device))
    if skey in _REST_OFF:
        return False
    ts = _tree_spec()
    if ts is None or getattr(ts, "gluon", None) is None:
        _REST_OFF[skey] = "tva kernel unavailable"
        _once(logging.WARNING, ("rest_gluon",), "%s: %s=1 but the tva kernel is unavailable (%s); rest stays on "
              "unified_attention", NAME, ENV_REST_TVA, getattr(ts, "GLUON_ERROR", "tree_spec not loaded"))
        return False
    R, mq = rest.num_reqs, rest.max_query_len
    rt = ts._RT[0] if getattr(ts, "_RT", None) else None
    shared = rt is not None and rt.bound and kind in rt.cfg.tva_chain
    if shared:
        var, sp = rt._tva_shape(kind, "chain", R, mq, group, kvh)
        mp = rt.cfg.min_split_tokens if rt.cfg.min_split_tokens is not None else 128
    else:
        hit = _REST_CFG.get((kind, R, mq, group, kvh))
        if hit is None:
            sms = torch.cuda.get_device_properties(query.device).multi_processor_count
            name, sp0 = ts.tva_default(kind, "chain", R, mq, group, kvh, sms)
            hit = _REST_CFG[(kind, R, mq, group, kvh)] = (ts.TVA_VARIANTS[name], sp0)
        var, sp = hit
        raw = os.environ.get("G4_TREE_MIN_SPLIT_TOKENS", "").strip()
        mp = int(raw) if raw else 128
    if not _tva_fits(var, head_dim):
        _REST_OFF[skey] = f"variant {var} does not fit head_dim {head_dim}"
        _once(logging.WARNING, ("rest_fit",) + skey, "%s: tva variant %s does not fit head_dim %d; rest stays on "
              "unified_attention", NAME, var, head_dim)
        return False
    ws = None
    if sp > 1:
        ws = (rt._tva_workspace(kind, R, mq, group, kvh, head_dim, var, sp) if shared
              else _rest_workspace(ts, kind, R, mq, group, kvh, head_dim, var, sp, query.device))
    if ws is None:
        sp = 1
    q = query if query.dim() == 3 else query.view(query.shape[0], -1, head_dim)
    out = output if output.dim() == 3 else output.view(output.shape[0], num_heads, head_dim)
    try:
        ts.tva_attention(q, key_cache, value_cache, attn_metadata.block_table[:R], attn_metadata.seq_lens[:R],
                         attn_metadata.query_start_loc[:R + 1], None, None, out, impl.scale, window, mq, sp, var, ws,
                         mp, 0)
    except Exception as e:  # noqa: BLE001 - compile / launch error before anything ran: upstream from now on
        _REST_OFF[skey] = f"{type(e).__name__}: {e}"[:300]
        _once(logging.WARNING, ("rest_fail",) + skey, "%s: tva launch for the mixed-step rest failed on %s layers "
              "(%s); unified_attention from now on", NAME, kind, _REST_OFF[skey])
        return False
    _once(logging.INFO, ("rest_on", kind, head_dim, group), "%s: mixed-step rest -> tva (%s layers, head_dim %d, %d q "
          "heads per KV head, window %d; first launch: %d requests, q_len <= %d, variant %s, splits %d, %s buffers)",
          NAME, kind, head_dim, group, window, R, mq, var, sp, "chain" if shared else "own")
    return True


# ------------------------------------------------------------------------------------------- v2 enable / fallback
_V2_STATE: dict = {}  # v2_key -> True (verified) | str (why not: falls back to v1 for that layer shape)


def v2_key(v, head_dim, group, num_kv, window, block_size, query) -> tuple:
    return (v.name, head_dim, group, num_kv, window, block_size, str(query.dtype), str(query.device))


def _v2_fail(key, why: str) -> None:
    if isinstance(_V2_STATE.get(key), str):
        return  # already failed and logged
    _V2_STATE[key] = why
    sliding = key[4] > 0
    to = (V2_FALLBACK if key[0].startswith((V3_PREFIX, V4_PREFIX)) else V1_FALLBACK)["sliding" if sliding
                                                                                    else "global"]
    _once(logging.WARNING, ("v2fail",) + tuple(key), "%s: Gluon variant %s disabled for %s (%s); falling back to %s",
          NAME, key[0], key[1:], why, to)


def v2_usable(key, check) -> bool:
    """Run ``check()`` (None = pass, str = why not; exceptions count as failure) once per key; cache the verdict."""
    st = _V2_STATE.get(key)
    if st is None:
        try:
            err = check()
        except Exception as e:  # noqa: BLE001 - Gluon compile errors, OOM, ...
            err = f"{type(e).__name__}: {e}"[:300]
        if err is None:
            _V2_STATE[key] = True
            _once(logging.INFO, ("v2ok",) + tuple(key), "%s: v2 variant %s passed its load-time paged check for %s",
                  NAME, key[0], key[1:])
        else:
            _v2_fail(key, f"load-time check: {err}")
        st = _V2_STATE[key]
    return st is True


def v2_check_case(window: int, block_size: int) -> list:
    """(context_len, q_len) per request of the load-time check batch: a decode/verify prefix (must stay untouched),
    a fresh chunk, and a chunk whose context reaches past the window (or 150 tokens for global layers)."""
    return [(5, 3), (0, 37), ((window + 29) if window > 0 else 150, 70)]


def v2_self_check(v, num_heads, num_kv, head_dim, window, block_size, dtype, device, scale,
                  atol: float = 3e-2, rtol: float = 2e-2) -> str | None:
    """Run v2 variant ``v`` on a small paged batch shaped like the layer and compare with the fp32 torch reference.
    Returns None on a match, else the reason. Same constexprs as the real launches (the compile is reused)."""
    if GLUON_ERROR is not None:
        return f"gluon unavailable: {GLUON_ERROR}"
    if dtype not in (torch.bfloat16, torch.float16):
        return f"dtype {dtype} (v2 needs bf16/fp16)"
    ctx_q = v2_check_case(window, block_size)
    g = torch.Generator().manual_seed(20261113)
    seq = [c + q for c, q in ctx_q]
    nblk = [-(-s // block_size) for s in seq]
    num_blocks = sum(nblk) + 3
    perm = torch.randperm(num_blocks, generator=g)
    bt = torch.zeros(len(seq), max(nblk) + 2, dtype=torch.int32)
    used = 0
    for i, nb in enumerate(nblk):
        bt[i, :nb] = perm[used:used + nb].int()
        used += nb
    kv = torch.randn(num_blocks, num_kv, block_size, 2 * head_dim, generator=g).to(dtype).to(device)
    key_cache, value_cache = kv.transpose(1, 2).split(head_dim, dim=-1)  # vLLM's strided K/V views
    qlens = [q for _, q in ctx_q]
    qsl_l = [0]
    for n in qlens:
        qsl_l.append(qsl_l[-1] + n)
    T = qsl_l[-1]
    query = torch.randn(T + 2, num_heads, head_dim, generator=g).to(dtype).to(device)
    qsl = torch.tensor(qsl_l, dtype=torch.int32, device=device)
    seq_lens = torch.tensor(seq, dtype=torch.int32, device=device)
    bt = bt.to(device)
    p = plan_from_query_start_loc(qsl_l, len(seq), T, max(qlens))
    out = torch.full_like(query, float("nan"))
    prefill_gluon(p, query, key_cache, value_cache, out, bt, qsl, seq_lens, scale, window, v)
    ref = torch.full(query.shape, float("nan"), dtype=torch.float32, device=device)
    paged_attention_torch(query, key_cache, value_cache, ref, bt, qsl, seq_lens, p.pf_reqs, scale, window)
    r0 = p.rest.num_tokens
    if not bool(torch.isnan(out[:r0]).all()) or not bool(torch.isnan(out[T:]).all()):
        return "wrote rows outside its requests"
    o, r = out[r0:T].float(), ref[r0:T]
    if not bool(torch.isfinite(o).all()):
        return "non-finite output"
    err = (o - r).abs()
    if bool((err > atol + rtol * r.abs()).any()):
        return f"mismatch vs torch reference: max_abs {float(err.max()):.4g} (atol {atol}, rtol {rtol})"
    return None


# ------------------------------------------------------------------------------------------------------ kernels
def gather_kv(cache, block_table_row, seq_len: int):
    """[seq_len, num_kv_heads, D] view-gather of one request's keys or values from the paged cache."""
    bs = cache.shape[1]
    idx = torch.arange(seq_len, device=cache.device)
    blocks = block_table_row[idx // bs].long()
    return cache[blocks, idx % bs]


def reference_attention(q, k, v, start: int, scale: float = 1.0, window: int = 0):
    """fp32 causal(/window) attention of q [T, H, D] at positions [start, start+T) over k, v [>= start+T, KVH, D]
    (q head h -> KV head h // G). Returns [T, H, D] fp32."""
    T, H, _ = q.shape
    S = start + T
    g = H // k.shape[1]
    kb = k[:S].float().repeat_interleave(g, dim=1)
    vb = v[:S].float().repeat_interleave(g, dim=1)
    s = torch.einsum("thd,shd->hts", q.float(), kb) * scale
    qpos = start + torch.arange(T, device=q.device)
    kpos = torch.arange(S, device=q.device)
    mask = kpos[None, :] <= qpos[:, None]
    if window > 0:
        mask &= (qpos[:, None] - kpos[None, :]) < window
    s = s.masked_fill(~mask[None], float("-inf"))
    return torch.einsum("hts,shd->thd", torch.softmax(s, dim=-1), vb)


def paged_attention_torch(query, key_cache, value_cache, output, block_table, cu_seqlens_q, seq_lens, reqs,
                          scale: float, window: int = 0) -> None:
    """Reference for requests ``reqs`` of a varlen batch over the paged cache (eager, slow; CPU/test path)."""
    cu = [int(x) for x in cu_seqlens_q.tolist()]
    sl = [int(x) for x in seq_lens.tolist()]
    for r in reqs:
        q0, T = cu[r], cu[r + 1] - cu[r]
        if T <= 0:
            continue
        S = sl[r]
        k = gather_kv(key_cache, block_table[r], S)
        v = gather_kv(value_cache, block_table[r], S)
        output[q0:q0 + T] = reference_attention(query[q0:q0 + T], k, v, S - T, scale, window).to(output.dtype)


def prefill_torch(p: Plan, query, key_cache, value_cache, output, block_table, seq_lens, scale, window) -> None:
    sl = seq_lens.tolist()
    for req, T, q0 in zip(p.pf_reqs, p.pf_qlen, p.pf_q0):
        S = int(sl[req])
        k = gather_kv(key_cache, block_table[req], S)
        v = gather_kv(value_cache, block_table[req], S)
        output[q0:q0 + T] = reference_attention(query[q0:q0 + T], k, v, S - T, scale, window).to(output.dtype)


if triton is not None:
    @triton.jit
    def _g4_pfa_tiles(acc, l_i, m_i, q_all, q_rows, k_base, v_base, bt_row, stride_kb, stride_ks, stride_vb,
                      stride_vs, offs_dv, qpos, lo, hi, kv_hi, qk_scale,
                      BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
                      BLOCK_SIZE: tl.constexpr, Q_IN_REGS: tl.constexpr, MASK: tl.constexpr, WINDOW: tl.constexpr):
        """Online-softmax update over KV tiles [lo, hi) (lo BLOCK_N-aligned), K/V gathered through the block table.
        MASK: causal/window masks and bounds checks against kv_hi; otherwise every key is visible to every row."""
        for n0 in range(lo, hi, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            n_ok = offs_n < kv_hi
            if MASK:
                blk = tl.load(bt_row + offs_n // BLOCK_SIZE, mask=n_ok, other=0).to(tl.int64)
            else:
                blk = tl.load(bt_row + offs_n // BLOCK_SIZE).to(tl.int64)
            slot = (offs_n % BLOCK_SIZE).to(tl.int64)
            k_off = blk * stride_kb + slot * stride_ks
            v_off = blk * stride_vb + slot * stride_vs
            if Q_IN_REGS:
                offs_d = tl.arange(0, HEAD_DIM)
                k_ptrs = k_base + k_off[:, None] + offs_d[None, :]
                if MASK:
                    k = tl.load(k_ptrs, mask=n_ok[:, None], other=0.0)
                else:
                    k = tl.load(k_ptrs)
                s = tl.dot(q_all, tl.trans(k))
            else:
                s = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
                for d0 in range(0, HEAD_DIM, BLOCK_D):
                    offs_d = d0 + tl.arange(0, BLOCK_D)
                    qc = tl.load(q_rows + offs_d[None, :])
                    k_ptrs = k_base + k_off[:, None] + offs_d[None, :]
                    if MASK:
                        kc = tl.load(k_ptrs, mask=n_ok[:, None], other=0.0)
                    else:
                        kc = tl.load(k_ptrs)
                    s += tl.dot(qc, tl.trans(kc))
            s = s * qk_scale
            if MASK:
                valid = (offs_n[None, :] <= qpos[:, None]) & n_ok[None, :]
                if WINDOW > 0:
                    valid = valid & ((qpos[:, None] - offs_n[None, :]) < WINDOW)
                s = tl.where(valid, s, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(s, axis=1))
                m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            else:
                m_new = tl.maximum(m_i, tl.max(s, axis=1))
                m_use = m_new
            alpha = tl.exp2(m_i - m_use)
            p = tl.exp2(s - m_use[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v_ptrs = v_base + v_off[:, None] + offs_dv[None, :]
            if MASK:
                vt = tl.load(v_ptrs, mask=n_ok[:, None], other=0.0)
            else:
                vt = tl.load(v_ptrs)
            acc = acc * alpha[:, None] + tl.dot(p.to(vt.dtype), vt)
            m_i = m_new
        return acc, l_i, m_i

    @triton.jit
    def _g4_pfa_fwd(
        Q, KC, VC, Out, BT, CU, SEQ, WORK, qk_scale,
        stride_qt, stride_qh, stride_kb, stride_ks, stride_kh, stride_vb, stride_vs, stride_vh,
        stride_ot, stride_oh, stride_bt,
        G: tl.constexpr, HEAD_DIM: tl.constexpr, WINDOW: tl.constexpr, BLOCK_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_DV: tl.constexpr,
        NUM_DV_BLOCKS: tl.constexpr, Q_IN_REGS: tl.constexpr,
    ):
        pid0 = tl.program_id(0)
        kvh = tl.program_id(1)
        w = pid0 // NUM_DV_BLOCKS
        dvb = pid0 % NUM_DV_BLOCKS          # dv programs of one work item adjacent -> share K/V/Q in L2
        req = tl.load(WORK + 2 * w)
        mb = tl.load(WORK + 2 * w + 1)
        q0 = tl.load(CU + req)
        T = tl.load(CU + req + 1) - q0
        start = tl.load(SEQ + req) - T      # context length (tokens before this chunk)

        offs_m = mb * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = offs_m < T * G
        t = tl.minimum(offs_m // G, T - 1)  # padded rows duplicate the last token (never stored)
        g = offs_m % G
        qpos = start + t
        q_rows = Q + (q0 + t)[:, None] * stride_qt + (kvh * G + g)[:, None] * stride_qh

        t_lo = (mb * BLOCK_M) // G
        t_hi = tl.minimum((mb * BLOCK_M + BLOCK_M - 1) // G, T - 1)
        hi = start + t_hi + 1
        c_full = ((start + t_lo + 1) // BLOCK_N) * BLOCK_N
        if WINDOW > 0:
            lo = tl.maximum(start + t_lo - WINDOW + 1, 0)
            a = (lo // BLOCK_N) * BLOCK_N
            w_full = tl.maximum(start + t_hi - WINDOW + 1, 0)
            w_full_blk = ((w_full + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        else:
            a = start * 0
            w_full_blk = start * 0
        b = tl.maximum(tl.minimum(w_full_blk, c_full), a)
        c = tl.maximum(c_full, b)

        bt_row = BT + req.to(tl.int64) * stride_bt
        k_base = KC + kvh * stride_kh
        v_base = VC + kvh * stride_vh
        offs_dv = dvb * BLOCK_DV + tl.arange(0, BLOCK_DV)
        if Q_IN_REGS:
            q_all = tl.load(q_rows + tl.arange(0, HEAD_DIM)[None, :])
        else:
            q_all = tl.zeros([1], dtype=tl.float32)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
        if WINDOW > 0:
            acc, l_i, m_i = _g4_pfa_tiles(acc, l_i, m_i, q_all, q_rows, k_base, v_base, bt_row, stride_kb, stride_ks,
                                          stride_vb, stride_vs, offs_dv, qpos, a, b, hi, qk_scale, BLOCK_M, HEAD_DIM,
                                          BLOCK_N, BLOCK_D, BLOCK_SIZE, Q_IN_REGS, True, WINDOW)
        acc, l_i, m_i = _g4_pfa_tiles(acc, l_i, m_i, q_all, q_rows, k_base, v_base, bt_row, stride_kb, stride_ks,
                                      stride_vb, stride_vs, offs_dv, qpos, b, c, hi, qk_scale, BLOCK_M, HEAD_DIM,
                                      BLOCK_N, BLOCK_D, BLOCK_SIZE, Q_IN_REGS, False, WINDOW)
        acc, l_i, m_i = _g4_pfa_tiles(acc, l_i, m_i, q_all, q_rows, k_base, v_base, bt_row, stride_kb, stride_ks,
                                      stride_vb, stride_vs, offs_dv, qpos, c, hi, hi, qk_scale, BLOCK_M, HEAD_DIM,
                                      BLOCK_N, BLOCK_D, BLOCK_SIZE, Q_IN_REGS, True, WINDOW)

        out = acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]
        o_ptrs = Out + (q0 + t)[:, None] * stride_ot + (kvh * G + g)[:, None] * stride_oh + offs_dv[None, :]
        tl.store(o_ptrs, out.to(Out.dtype.element_ty), mask=row_ok[:, None])


def prefill_triton(p: Plan, query, key_cache, value_cache, output, block_table, query_start_loc, seq_lens, scale,
                   window: int, v: Variant) -> None:
    T, H, D = query.shape
    num_kv = key_cache.shape[2]
    G = H // num_kv
    assert query.stride(2) == 1 and output.stride(2) == 1 and key_cache.stride(3) == 1 and value_cache.stride(3) == 1
    assert max(T * query.stride(0), T * output.stride(0)) < 2 ** 31  # 32-bit q/out address math
    work, n_work = p.work(G, v.block_m, query.device)
    if n_work == 0:
        return
    n_dv = D // v.block_dv
    _g4_pfa_fwd[(n_work * n_dv, num_kv)](
        query, key_cache, value_cache, output, block_table, query_start_loc, seq_lens, work,
        float(scale) * LOG2E,
        query.stride(0), query.stride(1),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
        output.stride(0), output.stride(1), block_table.stride(0),
        G=G, HEAD_DIM=D, WINDOW=int(window), BLOCK_SIZE=int(value_cache.shape[1]),
        BLOCK_M=v.block_m, BLOCK_N=v.block_n, BLOCK_D=v.block_d, BLOCK_DV=v.block_dv,
        NUM_DV_BLOCKS=n_dv, Q_IN_REGS=v.q_in_regs,
        num_warps=v.num_warps, num_stages=v.num_stages,
    )


# --------------------------------------------------------------------------------------------- v2 (Gluon, paged)
if gluon is not None:
    @gluon.jit
    def _g4_gl_issue_tile(smem, base, bt_row, n0, n_hi, stride_b, stride_s,
                          ROWS: gl.constexpr, HEAD_DIM: gl.constexpr, BLOCK_D: gl.constexpr,
                          BLOCK_SIZE: gl.constexpr, blk: gl.constexpr):
        """cp.async KV rows [n0, n0 + ROWS) of one request (rows >= n_hi zero-filled, their block-table entries never
        read) from the paged cache into smem: row j lives at page block_table[j // BLOCK_SIZE], slot
        j % BLOCK_SIZE (int64 offsets). BLOCK_D-wide column slices, one commit group."""
        offs_n = n0 + gl.arange(0, ROWS, layout=gl.SliceLayout(1, blk))
        n_ok = offs_n < n_hi
        page = gl.load(bt_row + offs_n // BLOCK_SIZE, mask=n_ok, other=0).to(gl.int64)
        row = page * stride_b + (offs_n % BLOCK_SIZE).to(gl.int64) * stride_s
        offs_d = gl.arange(0, BLOCK_D, layout=gl.SliceLayout(0, blk))
        msk = gl.expand_dims(n_ok, 1) & gl.expand_dims(offs_d < BLOCK_D, 0)
        rows = base + gl.expand_dims(row, 1)
        for i in gl.static_range(HEAD_DIM // BLOCK_D):
            cp.async_load(smem.slice(i * BLOCK_D, BLOCK_D, dim=1), rows + gl.expand_dims(i * BLOCK_D + offs_d, 0),
                          mask=msk)
        cp.commit_group()

    @gluon.jit
    def _g4_pfa_gl_fwd(
        Q, KC, VC, Out, BT, CU, SEQ, WORK, qk_scale,
        stride_qt, stride_qh, stride_kb, stride_ks, stride_kh, stride_vb, stride_vs, stride_vh,
        stride_ot, stride_oh, stride_bt,
        G: gl.constexpr, HEAD_DIM: gl.constexpr, WINDOW: gl.constexpr, BLOCK_SIZE: gl.constexpr,
        BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, BLOCK_D: gl.constexpr,
        WM: gl.constexpr, WN: gl.constexpr, NW: gl.constexpr, TPR: gl.constexpr, TPC: gl.constexpr,
        KW_QK: gl.constexpr, KW_PV: gl.constexpr, KV_SHARED: gl.constexpr,
    ):
        """kernels/prefill_attn_v2.py ``_fwd_gl`` (SPLITS 1) on a varlen batch: the program's (request, row block)
        comes from the work table, q offsets / context lengths from the device metadata, K/V from the paged cache."""
        mma: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[WM, WN], instr_shape=[16, 8])
        dot_a_qk: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=KW_QK)
        dot_b_qk: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=KW_QK)
        dot_a_pv: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=KW_PV)
        dot_b_pv: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=KW_PV)
        blk: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 8], threads_per_warp=[TPR, TPC],
                                             warps_per_cta=[NW, 1], order=[1, 0])
        smem_l: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=8, order=[1, 0])
        row_l: gl.constexpr = gl.SliceLayout(1, mma)
        col_l: gl.constexpr = gl.SliceLayout(0, mma)

        w = gl.program_id(0)
        kvh = gl.program_id(1)
        req = gl.load(WORK + 2 * w)
        mb = gl.load(WORK + 2 * w + 1)
        q0 = gl.load(CU + req)
        T = gl.load(CU + req + 1) - q0
        start = gl.load(SEQ + req) - T          # context length (tokens before this chunk)

        t_lo = (mb * BLOCK_M) // G
        t_hi = gl.minimum((mb * BLOCK_M + BLOCK_M - 1) // G, T - 1)
        hi = start + t_hi + 1
        if WINDOW > 0:
            j_lo = (gl.maximum(start + t_lo - WINDOW + 1, 0) // BLOCK_N) * BLOCK_N
        else:
            j_lo = start * 0
        j_hi = hi

        q_smem = gl.allocate_shared_memory(Q.dtype.element_ty, [BLOCK_M, HEAD_DIM], smem_l)
        k_smem = gl.allocate_shared_memory(KC.dtype.element_ty, [BLOCK_N, HEAD_DIM], smem_l)
        if KV_SHARED:
            v_smem = k_smem
        else:
            v_smem = gl.allocate_shared_memory(VC.dtype.element_ty, [BLOCK_N, HEAD_DIM], smem_l)

        # Q tile -> smem once (rows past T * G zero-filled, never stored)
        offs_qr = mb * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, blk))
        q_row = (q0 + offs_qr // G) * stride_qt + (kvh * G + offs_qr % G) * stride_qh
        offs_qd = gl.arange(0, BLOCK_D, layout=gl.SliceLayout(0, blk))
        q_msk = gl.expand_dims(offs_qr < T * G, 1) & gl.expand_dims(offs_qd < BLOCK_D, 0)
        for i in gl.static_range(HEAD_DIM // BLOCK_D):
            cp.async_load(q_smem.slice(i * BLOCK_D, BLOCK_D, dim=1),
                          Q + gl.expand_dims(q_row, 1) + gl.expand_dims(i * BLOCK_D + offs_qd, 0), mask=q_msk)
        cp.commit_group()

        bt_row = BT + req.to(gl.int64) * stride_bt
        k_base = KC + kvh * stride_kh
        v_base = VC + kvh * stride_vh
        _g4_gl_issue_tile(k_smem, k_base, bt_row, j_lo, j_hi, stride_kb, stride_ks, BLOCK_N, HEAD_DIM, BLOCK_D,
                          BLOCK_SIZE, blk)

        offs_m = mb * BLOCK_M + gl.arange(0, BLOCK_M, layout=row_l)
        qpos = start + gl.minimum(offs_m // G, T - 1)
        m_i = gl.full([BLOCK_M], float("-inf"), gl.float32, row_l)
        l_i = gl.zeros([BLOCK_M], gl.float32, row_l)
        acc = gl.zeros([BLOCK_M, HEAD_DIM], gl.float32, mma)

        for n0 in range(j_lo, j_hi, BLOCK_N):
            if KV_SHARED:
                cp.wait_group(0)
            else:
                _g4_gl_issue_tile(v_smem, v_base, bt_row, n0, j_hi, stride_vb, stride_vs, BLOCK_N, HEAD_DIM,
                                  BLOCK_D, BLOCK_SIZE, blk)                                     # V(j) in flight
                cp.wait_group(1)                                                                # Q, K(j) landed
            gl.barrier()
            s = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mma)
            for i in gl.static_range(HEAD_DIM // BLOCK_D):
                qa = q_smem.slice(i * BLOCK_D, BLOCK_D, dim=1).load(dot_a_qk)
                kb = k_smem.slice(i * BLOCK_D, BLOCK_D, dim=1).permute((1, 0)).load(dot_b_qk)
                s = mma_v2(qa, kb, s)
            gl.barrier()                                                                        # k_smem free
            if KV_SHARED:
                _g4_gl_issue_tile(v_smem, v_base, bt_row, n0, j_hi, stride_vb, stride_vs, BLOCK_N, HEAD_DIM,
                                  BLOCK_D, BLOCK_SIZE, blk)
            else:
                _g4_gl_issue_tile(k_smem, k_base, bt_row, n0 + BLOCK_N, j_hi, stride_kb, stride_ks, BLOCK_N,
                                  HEAD_DIM, BLOCK_D, BLOCK_SIZE, blk)

            offs_n = n0 + gl.arange(0, BLOCK_N, layout=col_l)
            valid = gl.expand_dims(offs_n, 0) <= gl.expand_dims(qpos, 1)
            if WINDOW > 0:
                valid = valid & ((gl.expand_dims(qpos, 1) - gl.expand_dims(offs_n, 0)) < WINDOW)
            s = gl.where(valid, s, float("-inf"))
            m_new = gl.maximum(m_i, gl.max(s, axis=1) * qk_scale)
            m_use = gl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = gl.exp2(m_i - m_use)
            p = gl.exp2(s * qk_scale - gl.expand_dims(m_use, 1))
            l_i = l_i * alpha + gl.sum(p, axis=1)
            acc = acc * gl.expand_dims(alpha, 1)
            pa = gl.convert_layout(p.to(VC.dtype.element_ty), dot_a_pv)
            m_i = m_new

            if KV_SHARED:
                cp.wait_group(0)
            else:
                cp.wait_group(1)                                                                # V(j) landed
            gl.barrier()
            vb = v_smem.load(dot_b_pv)
            acc = mma_v2(pa, vb, acc)
            gl.barrier()                                                                        # v_smem free
            if KV_SHARED:
                _g4_gl_issue_tile(k_smem, k_base, bt_row, n0 + BLOCK_N, j_hi, stride_kb, stride_ks, BLOCK_N,
                                  HEAD_DIM, BLOCK_D, BLOCK_SIZE, blk)
        cp.wait_group(0)

        offs_d = gl.arange(0, HEAD_DIM, layout=col_l)
        t = gl.minimum(offs_m // G, T - 1)
        head = kvh * G + offs_m % G
        st_msk = gl.expand_dims(offs_m < T * G, 1) & gl.expand_dims(offs_d < HEAD_DIM, 0)
        out = acc / gl.expand_dims(gl.where(l_i > 0.0, l_i, 1.0), 1)
        o_ptrs = Out + gl.expand_dims((q0 + t) * stride_ot + head * stride_oh, 1) + gl.expand_dims(offs_d, 0)
        gl.store(o_ptrs, out.to(Out.dtype.element_ty), mask=st_msk)

    @gluon.jit
    def _g4_pfa_gl3_fwd(
        Q, KC, VC, Out, BT, CU, SEQ, WORK, qk_scale,
        stride_qt, stride_qh, stride_kb, stride_ks, stride_kh, stride_vb, stride_vs, stride_vh,
        stride_ot, stride_oh, stride_bt,
        G: gl.constexpr, HEAD_DIM: gl.constexpr, WINDOW: gl.constexpr, BLOCK_SIZE: gl.constexpr,
        BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, BLOCK_D: gl.constexpr,
        WM: gl.constexpr, WN: gl.constexpr, NW: gl.constexpr, TPR: gl.constexpr, TPC: gl.constexpr,
        KW_QK: gl.constexpr, KW_PV: gl.constexpr, STAGES: gl.constexpr,
    ):
        """v3: ``_g4_pfa_gl_fwd`` with an S-deep K/V ring and masks only where needed. Commit-group order: Q,
        K0, V0, ..., K(S-2), V(S-2), K(S-1); iteration j issues V(j+S-1) (slot freed by PV(j-1)), waits K(j), QK,
        issues K(j+S) into K(j)'s slot, softmax, waits V(j), PV. Both waits see exactly 2S-1 newer groups (S = 1 is
        v2's FA2 schedule). Tiles past the causal end are zero-filled copies (keep the group count uniform)."""
        mma: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[WM, WN], instr_shape=[16, 8])
        dot_a_qk: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=KW_QK)
        dot_b_qk: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=KW_QK)
        dot_a_pv: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=KW_PV)
        dot_b_pv: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=KW_PV)
        blk: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 8], threads_per_warp=[TPR, TPC],
                                             warps_per_cta=[NW, 1], order=[1, 0])
        smem_l: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=8, order=[1, 0])
        row_l: gl.constexpr = gl.SliceLayout(1, mma)
        col_l: gl.constexpr = gl.SliceLayout(0, mma)

        w = gl.program_id(0)
        kvh = gl.program_id(1)
        req = gl.load(WORK + 2 * w)
        mb = gl.load(WORK + 2 * w + 1)
        q0 = gl.load(CU + req)
        T = gl.load(CU + req + 1) - q0
        start = gl.load(SEQ + req) - T          # context length (tokens before this chunk)

        t_lo = (mb * BLOCK_M) // G
        t_hi = gl.minimum((mb * BLOCK_M + BLOCK_M - 1) // G, T - 1)
        q_first = start + t_lo                  # smallest / largest query position of the block (padded rows
        q_last = start + t_hi                   # duplicate the last token)
        hi = q_last + 1
        if WINDOW > 0:
            j_lo = (gl.maximum(q_first - WINDOW + 1, 0) // BLOCK_N) * BLOCK_N
        else:
            j_lo = start * 0
        j_hi = hi

        q_smem = gl.allocate_shared_memory(Q.dtype.element_ty, [BLOCK_M, HEAD_DIM], smem_l)
        k_ring = gl.allocate_shared_memory(KC.dtype.element_ty, [STAGES, BLOCK_N, HEAD_DIM], smem_l)
        v_ring = gl.allocate_shared_memory(VC.dtype.element_ty, [STAGES, BLOCK_N, HEAD_DIM], smem_l)

        offs_qr = mb * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, blk))
        q_row = (q0 + offs_qr // G) * stride_qt + (kvh * G + offs_qr % G) * stride_qh
        offs_qd = gl.arange(0, BLOCK_D, layout=gl.SliceLayout(0, blk))
        q_msk = gl.expand_dims(offs_qr < T * G, 1) & gl.expand_dims(offs_qd < BLOCK_D, 0)
        for i in gl.static_range(HEAD_DIM // BLOCK_D):
            cp.async_load(q_smem.slice(i * BLOCK_D, BLOCK_D, dim=1),
                          Q + gl.expand_dims(q_row, 1) + gl.expand_dims(i * BLOCK_D + offs_qd, 0), mask=q_msk)
        cp.commit_group()

        bt_row = BT + req.to(gl.int64) * stride_bt
        k_base = KC + kvh * stride_kh
        v_base = VC + kvh * stride_vh
        for i in gl.static_range(STAGES - 1):
            _g4_gl_issue_tile(k_ring.index(i), k_base, bt_row, j_lo + i * BLOCK_N, j_hi, stride_kb, stride_ks,
                              BLOCK_N, HEAD_DIM, BLOCK_D, BLOCK_SIZE, blk)
            _g4_gl_issue_tile(v_ring.index(i), v_base, bt_row, j_lo + i * BLOCK_N, j_hi, stride_vb, stride_vs,
                              BLOCK_N, HEAD_DIM, BLOCK_D, BLOCK_SIZE, blk)
        _g4_gl_issue_tile(k_ring.index(STAGES - 1), k_base, bt_row, j_lo + (STAGES - 1) * BLOCK_N, j_hi,
                          stride_kb, stride_ks, BLOCK_N, HEAD_DIM, BLOCK_D, BLOCK_SIZE, blk)

        offs_m = mb * BLOCK_M + gl.arange(0, BLOCK_M, layout=row_l)
        qpos = start + gl.minimum(offs_m // G, T - 1)
        m_i = gl.full([BLOCK_M], float("-inf"), gl.float32, row_l)
        l_i = gl.zeros([BLOCK_M], gl.float32, row_l)
        acc = gl.zeros([BLOCK_M, HEAD_DIM], gl.float32, mma)

        for n0 in range(j_lo, j_hi, BLOCK_N):
            it = (n0 - j_lo) // BLOCK_N
            slot = it % STAGES
            _g4_gl_issue_tile(v_ring.index((it + STAGES - 1) % STAGES), v_base, bt_row, n0 + (STAGES - 1) * BLOCK_N,
                              j_hi, stride_vb, stride_vs, BLOCK_N, HEAD_DIM, BLOCK_D, BLOCK_SIZE, blk)
            cp.wait_group(2 * STAGES - 1)                                                       # Q, K(j) landed
            gl.barrier()
            k_cur = k_ring.index(slot)
            s = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mma)
            for i in gl.static_range(HEAD_DIM // BLOCK_D):
                qa = q_smem.slice(i * BLOCK_D, BLOCK_D, dim=1).load(dot_a_qk)
                kb = k_cur.slice(i * BLOCK_D, BLOCK_D, dim=1).permute((1, 0)).load(dot_b_qk)
                s = mma_v2(qa, kb, s)
            gl.barrier()                                                                        # K slot free
            _g4_gl_issue_tile(k_ring.index(slot), k_base, bt_row, n0 + STAGES * BLOCK_N, j_hi, stride_kb,
                              stride_ks, BLOCK_N, HEAD_DIM, BLOCK_D, BLOCK_SIZE, blk)

            # every key of the tile visible to every row (incl. the tail bound j_hi = q_last + 1): no mask
            need_mask = n0 + BLOCK_N - 1 > q_first
            if WINDOW > 0:
                need_mask = need_mask | (n0 <= q_last - WINDOW)
            if need_mask:
                offs_n = n0 + gl.arange(0, BLOCK_N, layout=col_l)
                valid = gl.expand_dims(offs_n, 0) <= gl.expand_dims(qpos, 1)
                if WINDOW > 0:
                    valid = valid & ((gl.expand_dims(qpos, 1) - gl.expand_dims(offs_n, 0)) < WINDOW)
                s = gl.where(valid, s, float("-inf"))
            m_new = gl.maximum(m_i, gl.max(s, axis=1) * qk_scale)
            m_use = gl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = gl.exp2(m_i - m_use)
            p = gl.exp2(s * qk_scale - gl.expand_dims(m_use, 1))
            l_i = l_i * alpha + gl.sum(p, axis=1)
            acc = acc * gl.expand_dims(alpha, 1)
            pa = gl.convert_layout(p.to(VC.dtype.element_ty), dot_a_pv)
            m_i = m_new

            cp.wait_group(2 * STAGES - 1)                                                       # V(j) landed
            gl.barrier()
            vb = v_ring.index(slot).load(dot_b_pv)
            acc = mma_v2(pa, vb, acc)
            gl.barrier()                                                                        # V slot free
        cp.wait_group(0)

        offs_d = gl.arange(0, HEAD_DIM, layout=col_l)
        t = gl.minimum(offs_m // G, T - 1)
        head = kvh * G + offs_m % G
        st_msk = gl.expand_dims(offs_m < T * G, 1) & gl.expand_dims(offs_d < HEAD_DIM, 0)
        out = acc / gl.expand_dims(gl.where(l_i > 0.0, l_i, 1.0), 1)
        o_ptrs = Out + gl.expand_dims((q0 + t) * stride_ot + head * stride_oh, 1) + gl.expand_dims(offs_d, 0)
        gl.store(o_ptrs, out.to(Out.dtype.element_ty), mask=st_msk)


# --- v4 kernel begin (identical in kernels/prefill_attn_v4.py and src/g4bench/patches/prefill_attn_g4.py) ---
if gluon is not None:
    @gluon.jit
    def _g4_v4_rows(bt_row, n0, n_hi, stride_kb, stride_ks,
                    ROWS: gl.constexpr, BLOCK_SIZE: gl.constexpr, PAGED: gl.constexpr, lay: gl.constexpr):
        """int64 element offsets (relative to the KV head base) of KV rows [n0, n0 + ROWS) of one request, and their
        validity (row < n_hi). PAGED: row j at page BT[req, j // BLOCK_SIZE], slot j % BLOCK_SIZE (table entries of
        invalid rows never read); else contiguous rows starting at BT[req, 0]."""
        offs_n = n0 + gl.arange(0, ROWS, layout=lay)
        ok = offs_n < n_hi
        if PAGED:
            page = gl.load(bt_row + offs_n // BLOCK_SIZE, mask=ok, other=0).to(gl.int64)
            row = page * stride_kb + (offs_n % BLOCK_SIZE).to(gl.int64) * stride_ks
        else:
            row = (gl.load(bt_row) + offs_n).to(gl.int64) * stride_ks
        return row, ok

    @gluon.jit
    def _g4_v4_issue(dst, k_base, v_base, rows, ok, C2: gl.constexpr, NC: gl.constexpr, CD: gl.constexpr,
                     blk: gl.constexpr):
        """cp.async chunk C2 of a KV tile into ring slot ``dst`` as one commit group: C2 < NC -> K[:, C2*CD +: CD],
        else V[:, (C2-NC)*CD +: CD]; invalid rows zero-filled."""
        offs_d = gl.arange(0, CD, layout=gl.SliceLayout(0, blk))
        msk = gl.expand_dims(ok, 1) & gl.expand_dims(offs_d < CD, 0)
        if C2 < NC:
            ptrs = k_base + gl.expand_dims(rows, 1) + gl.expand_dims(C2 * CD + offs_d, 0)
        else:
            ptrs = v_base + gl.expand_dims(rows, 1) + gl.expand_dims((C2 - NC) * CD + offs_d, 0)
        cp.async_load(dst, ptrs, mask=msk)
        cp.commit_group()

    @gluon.jit
    def _g4_v4_step_issue(ring, g0, k_base, v_base, r_cur, ok_cur, r_nxt, ok_nxt, C2: gl.constexpr,
                          NC: gl.constexpr, CD: gl.constexpr, STAGES: gl.constexpr, STATIC_SLOTS: gl.constexpr,
                          blk: gl.constexpr):
        """Issue stream chunk g0 + C2 (C2 >= 2 * NC: chunk C2 - 2 * NC of the next KV tile) into its ring slot."""
        if STATIC_SLOTS:
            dst = ring.index(C2 % STAGES)
        else:
            dst = ring.index((g0 + C2) % STAGES)
        if C2 < 2 * NC:
            _g4_v4_issue(dst, k_base, v_base, r_cur, ok_cur, C2, NC, CD, blk)
        else:
            _g4_v4_issue(dst, k_base, v_base, r_nxt, ok_nxt, C2 - 2 * NC, NC, CD, blk)

    @gluon.jit
    def _g4_pfa_v4_fwd(
        Q, KC, VC, Out, BT, CU, SEQ, WORK, qk_scale,
        stride_qt, stride_qh, stride_kb, stride_ks, stride_kh, stride_ot, stride_oh, stride_bt,
        G: gl.constexpr, HEAD_DIM: gl.constexpr, WINDOW: gl.constexpr, BLOCK_SIZE: gl.constexpr,
        PAGED: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, CD: gl.constexpr, NC: gl.constexpr,
        STAGES: gl.constexpr, STATIC_SLOTS: gl.constexpr, WM: gl.constexpr, WN: gl.constexpr, NW: gl.constexpr,
        TPR: gl.constexpr, TPC: gl.constexpr, KW_QK: gl.constexpr, KW_PV: gl.constexpr,
        P_PP: gl.constexpr, P_MP: gl.constexpr,
    ):
        """v4 chunk-streamed prefill attention over a varlen batch (see kernels/prefill_attn_v4.py). Program =
        (work item, KV head); work item = (request, row block) from WORK. K and V share strides (one row-offset
        vector per tile). Commit-group order: Q, then the chunk stream; before consuming stream chunk g every
        thread waits until at most STAGES - 2 newer groups are pending, then one barrier; the copy of chunk
        g + STAGES - 1 then reuses the slot chunk g - 1 occupied."""
        L: gl.constexpr = STAGES - 1
        mma: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[WM, WN], instr_shape=[16, 8])
        dot_a_qk: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=KW_QK)
        dot_b_qk: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=KW_QK)
        dot_a_pv: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=KW_PV)
        dot_b_pv: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=KW_PV)
        blk: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 8], threads_per_warp=[TPR, TPC],
                                             warps_per_cta=[NW, 1], order=[1, 0])
        smem_l: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=8, order=[1, 0])
        row_l: gl.constexpr = gl.SliceLayout(1, mma)
        col_l: gl.constexpr = gl.SliceLayout(0, mma)
        nrow_l: gl.constexpr = gl.SliceLayout(1, blk)

        w = gl.program_id(0)
        kvh = gl.program_id(1)
        req = gl.load(WORK + 2 * w)
        mb = gl.load(WORK + 2 * w + 1)
        q0 = gl.load(CU + req)
        T = gl.load(CU + req + 1) - q0
        start = gl.load(SEQ + req) - T          # context length (tokens before this chunk)

        t_lo = (mb * BLOCK_M) // G
        t_hi = gl.minimum((mb * BLOCK_M + BLOCK_M - 1) // G, T - 1)
        q_first = start + t_lo                  # smallest / largest query position of the block
        q_last = start + t_hi                   # (padded rows duplicate the last token, never stored)
        j_hi = q_last + 1
        if WINDOW > 0:
            j_lo = (gl.maximum(q_first - WINDOW + 1, 0) // BLOCK_N) * BLOCK_N
        else:
            j_lo = start * 0

        q_smem = gl.allocate_shared_memory(Q.dtype.element_ty, [BLOCK_M, HEAD_DIM], smem_l)
        ring = gl.allocate_shared_memory(KC.dtype.element_ty, [STAGES, BLOCK_N, CD], smem_l)

        # Q tile -> smem once (rows past T * G zero-filled, never stored)
        offs_qr = mb * BLOCK_M + gl.arange(0, BLOCK_M, layout=nrow_l)
        q_row = (q0 + offs_qr // G) * stride_qt + (kvh * G + offs_qr % G) * stride_qh
        offs_qd = gl.arange(0, CD, layout=gl.SliceLayout(0, blk))
        q_msk = gl.expand_dims(offs_qr < T * G, 1) & gl.expand_dims(offs_qd < CD, 0)
        for i in gl.static_range(NC):
            cp.async_load(q_smem.slice(i * CD, CD, dim=1),
                          Q + gl.expand_dims(q_row, 1) + gl.expand_dims(i * CD + offs_qd, 0), mask=q_msk)
        cp.commit_group()

        bt_row = BT + req.to(gl.int64) * stride_bt
        k_base = KC + kvh * stride_kh
        v_base = VC + kvh * stride_kh
        r_cur, ok_cur = _g4_v4_rows(bt_row, j_lo, j_hi, stride_kb, stride_ks, BLOCK_N, BLOCK_SIZE, PAGED, nrow_l)
        for c in gl.static_range(L):            # prologue: stream chunks 0 .. L-1 (all in the first tile)
            _g4_v4_issue(ring.index(c), k_base, v_base, r_cur, ok_cur, c, NC, CD, blk)

        offs_m = mb * BLOCK_M + gl.arange(0, BLOCK_M, layout=row_l)
        qpos = start + gl.minimum(offs_m // G, T - 1)
        m_i = gl.full([BLOCK_M], float("-inf"), gl.float32, row_l)
        l_i = gl.zeros([BLOCK_M], gl.float32, row_l)
        acc0 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc1 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc2 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc3 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc4 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc5 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc6 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        acc7 = gl.zeros([BLOCK_M, CD], gl.float32, mma)
        if WN > 1:
            p_l: gl.constexpr = gl.SwizzledSharedLayout(vec=8, per_phase=P_PP, max_phase=P_MP, order=[1, 0])
            p_smem = gl.allocate_shared_memory(VC.dtype.element_ty, [BLOCK_M, BLOCK_N], p_l)

        for n0 in range(j_lo, j_hi, BLOCK_N):
            g0 = ((n0 - j_lo) // BLOCK_N) * (2 * NC)    # stream index of this tile's first chunk
            r_nxt, ok_nxt = _g4_v4_rows(bt_row, n0 + BLOCK_N, j_hi, stride_kb, stride_ks, BLOCK_N, BLOCK_SIZE,
                                        PAGED, nrow_l)
            # ---- S = Q K^T over NC K chunks
            s = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mma)
            for c in gl.static_range(NC):
                cp.wait_group(L - 1)
                gl.barrier()
                _g4_v4_step_issue(ring, g0, k_base, v_base, r_cur, ok_cur, r_nxt, ok_nxt, c + L, NC, CD, STAGES,
                                  STATIC_SLOTS, blk)
                qa = q_smem.slice(c * CD, CD, dim=1).load(dot_a_qk)
                if STATIC_SLOTS:
                    k_sl = ring.index(c % STAGES)
                else:
                    k_sl = ring.index((g0 + c) % STAGES)
                kb = k_sl.permute((1, 0)).load(dot_b_qk)
                s = mma_v2(qa, kb, s)

            # ---- online softmax (masks only where some key is invisible to some row)
            need_mask = n0 + BLOCK_N - 1 > q_first
            if WINDOW > 0:
                need_mask = need_mask | (n0 <= q_last - WINDOW)
            if need_mask:
                offs_n = n0 + gl.arange(0, BLOCK_N, layout=col_l)
                valid = gl.expand_dims(offs_n, 0) <= gl.expand_dims(qpos, 1)
                if WINDOW > 0:
                    valid = valid & ((gl.expand_dims(qpos, 1) - gl.expand_dims(offs_n, 0)) < WINDOW)
                s = gl.where(valid, s, float("-inf"))
            m_new = gl.maximum(m_i, gl.max(s, axis=1) * qk_scale)
            m_use = gl.where(m_new == float("-inf"), 0.0, m_new)
            alpha_r = gl.exp2(m_i - m_use)
            alpha = gl.expand_dims(alpha_r, 1)
            p = gl.exp2(s * qk_scale - gl.expand_dims(m_use, 1))
            l_i = l_i * alpha_r + gl.sum(p, axis=1)
            m_i = m_new
            acc0 = acc0 * alpha
            acc1 = acc1 * alpha
            if NC > 2:
                acc2 = acc2 * alpha
                acc3 = acc3 * alpha
            if NC > 4:
                acc4 = acc4 * alpha
                acc5 = acc5 * alpha
                acc6 = acc6 * alpha
                acc7 = acc7 * alpha
            if WN > 1:   # P rows are needed by all WN warps of a warp row: exchange through shared memory
                p_smem.store(p.to(VC.dtype.element_ty))
                gl.barrier()
                pa = p_smem.load(dot_a_pv)
            else:        # each warp owns full S rows: P stays in registers
                pa = gl.convert_layout(p.to(VC.dtype.element_ty), dot_a_pv)

            # ---- O[:, c*CD +: CD] += P V[:, c*CD +: CD] over NC V chunks
            for c in gl.static_range(NC):
                cp.wait_group(L - 1)
                gl.barrier()
                _g4_v4_step_issue(ring, g0, k_base, v_base, r_cur, ok_cur, r_nxt, ok_nxt, NC + c + L, NC, CD,
                                  STAGES, STATIC_SLOTS, blk)
                if STATIC_SLOTS:
                    v_sl = ring.index((NC + c) % STAGES)
                else:
                    v_sl = ring.index((g0 + NC + c) % STAGES)
                vb = v_sl.load(dot_b_pv)
                if c == 0:
                    acc0 = mma_v2(pa, vb, acc0)
                if c == 1:
                    acc1 = mma_v2(pa, vb, acc1)
                if c == 2:
                    acc2 = mma_v2(pa, vb, acc2)
                if c == 3:
                    acc3 = mma_v2(pa, vb, acc3)
                if c == 4:
                    acc4 = mma_v2(pa, vb, acc4)
                if c == 5:
                    acc5 = mma_v2(pa, vb, acc5)
                if c == 6:
                    acc6 = mma_v2(pa, vb, acc6)
                if c == 7:
                    acc7 = mma_v2(pa, vb, acc7)
            r_cur = r_nxt
            ok_cur = ok_nxt
        cp.wait_group(0)

        t = gl.minimum(offs_m // G, T - 1)
        head = kvh * G + offs_m % G
        inv = gl.expand_dims(1.0 / gl.where(l_i > 0.0, l_i, 1.0), 1)
        o_rows = Out + gl.expand_dims((q0 + t) * stride_ot + head * stride_oh, 1)
        row_ok = gl.expand_dims(offs_m < T * G, 1)
        for c in gl.static_range(NC):
            offs_d = c * CD + gl.arange(0, CD, layout=col_l)
            st_msk = row_ok & gl.expand_dims(offs_d < HEAD_DIM, 0)
            if c == 0:
                o = acc0
            if c == 1:
                o = acc1
            if c == 2:
                o = acc2
            if c == 3:
                o = acc3
            if c == 4:
                o = acc4
            if c == 5:
                o = acc5
            if c == 6:
                o = acc6
            if c == 7:
                o = acc7
            gl.store(o_rows + gl.expand_dims(offs_d, 0), (o * inv).to(Out.dtype.element_ty), mask=st_msk)
# --- v4 kernel end ---


def prefill_gluon(p: Plan, query, key_cache, value_cache, output, block_table, query_start_loc, seq_lens, scale,
                  window: int, v: V2Variant) -> None:
    """Launch the paged v2 / v3 / v4 Gluon kernel for the plan's prefill requests (raises if Gluon is unavailable)."""
    if gluon is None:
        raise RuntimeError(f"gluon unavailable: {GLUON_ERROR}")
    T, H, D = query.shape
    num_kv = key_cache.shape[2]
    G = H // num_kv
    assert query.stride(2) == 1 and output.stride(2) == 1 and key_cache.stride(3) == 1 and value_cache.stride(3) == 1
    assert key_cache.dtype == value_cache.dtype == query.dtype and query.dtype in (torch.bfloat16, torch.float16)
    assert max(T * query.stride(0), T * output.stride(0)) < 2 ** 31  # 32-bit q/out address math
    work, n_work = p.work(G, v.block_m, query.device)
    if n_work == 0:
        return
    if is_v4(v):
        # one row-offset vector serves K and V: they must share strides (vLLM's split views of one cache tensor do)
        if key_cache.shape != value_cache.shape or key_cache.stride()[:3] != value_cache.stride()[:3]:
            raise RuntimeError(f"{v.name}: K/V caches with different strides {key_cache.stride()} / "
                               f"{value_cache.stride()}")
        err = v4_fit_error(v, D, G)
        if err:
            raise RuntimeError(f"{v.name}: {err}")
        _g4_pfa_v4_fwd[(n_work, num_kv)](
            query, key_cache, value_cache, output, block_table, query_start_loc, seq_lens, work,
            float(scale) * LOG2E, query.stride(0), query.stride(1),
            key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
            output.stride(0), output.stride(1), block_table.stride(0),
            G=G, HEAD_DIM=D, WINDOW=int(window), BLOCK_SIZE=int(value_cache.shape[1]), PAGED=True,
            **v4_launch_meta(v, D))
        return
    tpc = min(32, v.block_d // 8)
    args = (query, key_cache, value_cache, output, block_table, query_start_loc, seq_lens, work,
            float(scale) * LOG2E,
            query.stride(0), query.stride(1),
            key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
            value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
            output.stride(0), output.stride(1), block_table.stride(0))
    meta = dict(G=G, HEAD_DIM=D, WINDOW=int(window), BLOCK_SIZE=int(value_cache.shape[1]),
                BLOCK_M=v.block_m, BLOCK_N=v.block_n, BLOCK_D=v.block_d,
                WM=v.wm, WN=v.wn, NW=v.wm * v.wn, TPR=32 // tpc, TPC=tpc, KW_QK=v.kw_qk, KW_PV=v.kw_pv,
                num_warps=v.wm * v.wn)
    if is_v3(v):
        _g4_pfa_gl3_fwd[(n_work, num_kv)](*args, STAGES=int(v.stages), **meta)
    else:
        _g4_pfa_gl_fwd[(n_work, num_kv)](*args, KV_SHARED=v.kv_shared, **meta)
