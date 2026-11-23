"""Image patch ``draft_kv_fp8``: the MTP draft reads an FP8 shadow of the target KV it shares (draft-only).

Target: ``vllm/v1/worker/gpu/model_runner.py`` of the pinned image (vLLM v0.33.0, Model Runner V2). This file is
ALSO the runtime: the image build copies ``src/g4bench/patches`` to ``/opt/g4patches``, ``patch_text`` embeds this
file's absolute path, and the hook loads it by path only when ``G4_DRAFT_KV_FP8`` is set.

Why (kernels/trace_draft.py on the 1K x 64 / 1K x 16 profiles; kernels/draft_attn_l2_bench.py): the Gemma 4 12B MTP
draft has 4 layers (sliding, sliding, sliding, full) and every one reads the target's LAST layer of its kind
(gemma4/speculator.py ``_setup_gemma4_kv_sharing``). Per draft pass the three sliding layers re-read the same 1024-token
window (64 requests: 3 x 512 MB), so the draft's ``kernel_unified_attention`` is 4.8 of the 7.2 ms the draft costs in
a 50 ms decode step at 64 requests (3.3 of 7.2 at 16), at the HBM floor; L2 placement (reverse order, evict hints)
gains nothing (512 MB >> 128 MB L2, and the draft's weights stream through in between). Reading an FP8 copy halves
those bytes: bench 5.45 -> 3.63 ms per step at 64 requests x 4 passes, 3.45 -> 2.38 ms at 16 x 10.

What it does (``setup(runner)``, called once from ``initialize_kv_cache`` right after the KV caches are bound, i.e.
before any CUDA graph is captured):
  * for each target layer that draft layers share (``kv_sharing_target_layer_name``), of the kinds selected by
    ``G4_DRAFT_KV_FP8`` (``1``/``sliding``: the sliding layer; ``full``; ``all``: both; the FP8 unified-attention
    2D variant for the head_dim-512 full layer needs 115 KB shared memory on sm_120, over the 99 KB limit, so the full
    layer reads FP8 only on 3D split-K calls, which is every chain draft pass up to the full group's threshold), allocates an FP8 e4m3 tensor with
    the same shape and dimension order as that layer's KV view (dense), only if the free device memory covers it
    plus 1.5 GiB (else it logs and leaves everything upstream);
  * mirrors every KV write of those target layers: the target impl's ``do_kv_cache_update`` (instance attribute)
    runs upstream's ``triton_reshape_and_cache_flash`` and then the same kernel into the shadow with
    kv_cache_dtype ``fp8_e4m3`` and the layer's own k/v scales (1.0 for the BF16 cache; saturating cast);
  * the draft layers' impl ``forward`` (instance attribute) passes the shadow instead of the shared BF16 cache, with
    the per-tensor FP8 dequant mode (``KVQuantMode.FP8_PER_TENSOR``, k/v descale = the layer's 1.0 scales), when the
    draft batch has at least ``G4_DRAFT_KV_FP8_MIN_REQS`` (default 5) requests and at most 8 query tokens per request,
    i.e. chain draft passes; tree steps (<= 4 requests) and long draft prefills (prefill_attn_g4 reads BF16 only)
    keep the BF16 cache; the full layer additionally only when the call takes the 3D split-K path (``split_k_3d``);
  * the tree runtime's KV compaction (tree_spec ``_compactor``) also moves the shadow (``_g4_dkv_shadow``), so the
    copy stays equal to FP8(target KV) slot by slot.
Lossless for the served output: the target never reads the shadow; its KV, weights and attention stay BF16. Only
the draft's attention inputs are rounded (e4m3, scale 1: Gemma 4 RMS-normalises K and V), which can only move
acceptance. Graph safety: the shadow is allocated before capture, wrappers are plain Python around fixed-shape
launches. Env unset: the hook returns before importing anything; the runner is upstream.
"""

from __future__ import annotations

import pathlib

NAME = "draft_kv_fp8"
MODULE = "vllm"
RELPATH = "v1/worker/gpu/model_runner.py"
MARKER = "# g4bench:draft_kv_fp8"
ENV = "G4_DRAFT_KV_FP8"
RUNTIME_PATH = str(pathlib.Path(__file__).resolve())

HELPER_ANCHOR = """\


class GPUModelRunner(LoRAModelRunnerMixin):
"""
HELPER_TEMPLATE = '''\


{marker} (g4inference-optimization-lab image patch): the MTP draft reads an FP8 shadow of
# the target KV it shares when {env} is set (runtime: {runtime}). Unset: upstream.
def _g4_dkv_setup(runner):
    import os

    if os.environ.get("{env}", "").strip() in ("", "0"):
        return
    import importlib.util

    spec = importlib.util.spec_from_file_location("g4_draft_kv_fp8", {runtime!r})
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.setup(runner)
'''

INIT_ANCHOR = """\
        self.model_state.initialize_kv_cache(self.kv_cache_config, self.block_tables)
"""
INIT_ADD = f"""\
        _g4_dkv_setup(self)  {MARKER}
"""


class PatchError(RuntimeError):
    pass


def edits(runtime_path: str = RUNTIME_PATH) -> tuple[tuple[str, str], ...]:
    helper = HELPER_TEMPLATE.format(marker=MARKER, env=ENV, runtime=runtime_path)
    return ((HELPER_ANCHOR, helper + HELPER_ANCHOR), (INIT_ANCHOR, INIT_ANCHOR + INIT_ADD))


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


# ------------------------------------------------------------------------------------------------------ runtime
def parse_kinds(value: str) -> tuple[str, ...]:
    v = (value or "").strip().lower()
    if v in ("", "0"):
        return ()
    if v in ("1", "sliding"):
        return ("sliding",)
    if v in ("all", "sliding,full", "full,sliding"):
        return ("sliding", "full")
    if v == "full":
        return (v,)
    raise ValueError(f"{ENV}={value!r}: expected 1 (= sliding) | sliding | full | all")


def dense_like(t, dtype):
    """Dense tensor with t's shape and t's dimension order (strides sorted like t's); zeroed for 1-byte dtypes."""
    import torch

    order = sorted(range(t.dim()), key=lambda d: (-t.stride(d), d))
    base = torch.empty([t.shape[d] for d in order], dtype=dtype, device=t.device)
    if base.element_size() == 1:
        base.view(torch.uint8).zero_()
    inv = [order.index(d) for d in range(t.dim())]
    return base.permute(inv)


def split_k_3d(md, num_seqs: int, max_q: int, num_tokens: int) -> bool:
    """True when unified_attention will take its 3D (split-K) path for this full-attention call (BLOCK_Q 1 at
    16 query heads per KV head): the FP8 2D variant at head_dim 512 needs 115 KB shared memory on sm_120 (> 99 KB),
    the 3D one compiles (kernels/draft_attn_l2_bench.py --compile-check), so full layers read FP8 only then."""
    thr = getattr(md, "seq_threshold_3D", None)
    sm = getattr(md, "softmax_segm_max", None)
    return (thr is not None and sm is not None and num_seqs * max_q <= thr and sm.shape[0] >= num_tokens
            and getattr(md, "num_par_softmax_segments", None) is not None)


def _is_sliding(impl) -> bool:
    sw = getattr(impl, "sliding_window", None)
    return isinstance(sw, tuple) and len(sw) == 2 and sw[0] >= 0


def setup(runner) -> None:
    import logging
    import os

    import torch

    log = logging.getLogger("vllm.g4bench.draft_kv_fp8")
    kinds = parse_kinds(os.environ.get(ENV, ""))
    if not kinds:
        return
    min_reqs = int(os.environ.get("G4_DRAFT_KV_FP8_MIN_REQS", "5") or 5)
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import triton_reshape_and_cache_flash as rc
    from vllm.v1.attention.ops.triton_unified_attention import KVQuantMode

    ctx = runner.compilation_config.static_forward_context
    pairs: dict = {}
    for name, layer in ctx.items():
        tgt = getattr(layer, "kv_sharing_target_layer_name", None)
        if tgt and tgt in ctx:
            pairs.setdefault(tgt, []).append(layer)
    plan = []
    for tgt, drafts in sorted(pairs.items()):
        tl = ctx[tgt]
        impl = getattr(tl, "impl", None)
        kv = getattr(tl, "kv_cache", None)
        if isinstance(kv, (list, tuple)):
            kv = kv[0] if kv else None
        kind = "sliding" if _is_sliding(impl) else "full"
        ok = (type(impl).__name__ == "TritonAttentionImpl" and getattr(impl, "kv_cache_dtype", None) == "auto"
              and not getattr(impl, "_is_per_token_head_quant", False) and isinstance(kv, torch.Tensor)
              and kv.dim() == 4 and kv.numel() > 0 and kv.dtype == torch.bfloat16
              and all(type(getattr(d, "impl", None)).__name__ == "TritonAttentionImpl" for d in drafts))
        if not ok:
            log.warning("g4bench draft_kv_fp8: %s (%s) not eligible (impl %s, kv %s); skipped", tgt, kind,
                        type(impl).__name__, None if kv is None else (tuple(kv.shape), kv.dtype))
            continue
        if kind in kinds:
            plan.append((tgt, tl, kv, drafts, kind))
    if not plan:
        log.warning("g4bench draft_kv_fp8: no shared target layer selected (%s); upstream", kinds)
        return
    need = sum(kv.numel() for _, _, kv, _, _ in plan)  # 1 byte per element
    free, _total = torch.cuda.mem_get_info(plan[0][2].device)
    margin = int(1.5 * 2**30)
    if free < need + margin:
        log.warning("g4bench draft_kv_fp8: %.2f GiB of shadows do not fit (free %.2f GiB, margin 1.5); upstream",
                    need / 2**30, free / 2**30)
        return
    fp8 = torch.float8_e4m3fn
    for tgt, tl, kv, drafts, kind in plan:
        sh = dense_like(kv, fp8)
        tl._g4_dkv_shadow = sh
        impl = tl.impl
        sk, sv = sh.transpose(1, 2).split(impl.head_size, dim=-1)
        # setup runs once per initialize_kv_cache (MRv2 also initialises a small profiling cache first): always
        # wrap the upstream methods, never a previous wrapper
        orig_upd = impl.__dict__.setdefault("_g4_dkv_orig_upd", impl.do_kv_cache_update)

        def upd(layer, key, value, kv_cache, slot_mapping, _o=orig_upd, _k=sk, _v=sv):
            _o(layer, key, value, kv_cache, slot_mapping)
            rc(key, value, _k, _v, slot_mapping, "fp8_e4m3", layer._k_scale, layer._v_scale)

        impl.do_kv_cache_update = upd
        for d in drafts:
            dimpl = d.impl
            base_mode = dimpl.__dict__.setdefault("_g4_dkv_base_mode", dimpl._kv_quant_mode)
            orig_fwd = dimpl.__dict__.setdefault("_g4_dkv_orig_fwd", dimpl.forward)

            def fwd(layer, query, key, value, kv_cache, attn_metadata, *a, _o=orig_fwd, _s=sh, _i=dimpl,
                    _m=base_mode, _full=(kind == "full"), **kw):
                sl = getattr(attn_metadata, "seq_lens", None)
                mq = getattr(attn_metadata, "max_query_len", None)
                if (sl is not None and sl.shape[0] >= min_reqs and mq is not None and mq <= 8
                        and (not _full or split_k_3d(attn_metadata, sl.shape[0], mq, query.shape[0]))):
                    _i._kv_quant_mode = KVQuantMode.FP8_PER_TENSOR
                    try:
                        return _o(layer, query, key, value, _s, attn_metadata, *a, **kw)
                    finally:
                        _i._kv_quant_mode = _m
                return _o(layer, query, key, value, kv_cache, attn_metadata, *a, **kw)

            dimpl.forward = fwd
        log.info("g4bench draft_kv_fp8: %s (%s) -> FP8 shadow %s (%.2f GiB) read by %d draft layers at >= %d requests",
                 tgt, kind, tuple(sh.shape), sh.numel() / 2**30, len(drafts), min_reqs)
