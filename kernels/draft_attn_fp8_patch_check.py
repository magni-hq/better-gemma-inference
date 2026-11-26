"""GPU check: draft_kv_fp8 with G4_DRAFT_ATTN_FP8=1 (split-K FP8 draft attention) vs upstream unified_attention.

Run on Modal inside the pinned vLLM image:
    g4bench modal script --path kernels/draft_attn_fp8_patch_check.py --execute
Builds real vLLM ``TritonAttentionImpl`` objects for the two shared target layers (sliding: 8 KV heads x 256, window
1024, block 16; full: 1 KV head x 512, block 64) and their draft layers (3 sliding, 1 full; 16 q heads), a fake runner
whose static_forward_context links them, and runs ``draft_kv_fp8.setup`` (shadows + wrappers + kernel warm-up). Then,
per case (layer kind x cache layout x requests x q_len mix x padded requests), it fills the shadow with random e4m3,
calls the wrapped draft forward (our kernel) and the upstream forward on the same shadow with the per-tensor FP8 mode
(exactly the non-dfa shadow path), eagerly and replayed from a captured CUDA graph after changing q and seq_lens in
place, and records max |ours - upstream|, max |ours - fp32 reference|, max |upstream - reference|, and that padding
rows of ``output`` are untouched. Also: fallback cases (q_len 9, < min_reqs requests) must equal upstream bitwise.
Writes $G4_OUT_DIR/draft_attn_fp8_patch_check.json; exit 1 on any failure.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import sys
import time
import types

import torch

REPO = pathlib.Path(__file__).resolve().parents[1]
T0 = time.time()
TOL = 2e-2
FP8 = torch.float8_e4m3fn


def log(obj):
    print(json.dumps({"t": round(time.time() - T0, 1), **obj}, default=str), flush=True)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


LAYERS = {"sliding": dict(kvh=8, d=256, bs=16, window=1024, n_draft=3),
          "full": dict(kvh=1, d=512, bs=64, window=None, n_draft=1)}
H = 16


def kv_tensor(L, nblk, layout, dev):
    """Target BF16 KV in logical (blocks, KVH, block_size, 2 * hd) order; 'hnd' dense, 'nhd' = slot-major physical."""
    if layout == "hnd":
        return torch.zeros((nblk, L["kvh"], L["bs"], 2 * L["d"]), dtype=torch.bfloat16, device=dev)
    return torch.zeros((nblk, L["bs"], L["kvh"], 2 * L["d"]), dtype=torch.bfloat16, device=dev).transpose(1, 2)


def build(layout, dev, max_reqs, nblk):
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

    ctx, info = {}, {}
    for kind, L in LAYERS.items():
        tname = f"target.{kind}"
        timpl = TritonAttentionImpl(H, L["d"], 1.0, L["kvh"], None, L["window"], "auto")
        one = torch.ones((), dtype=torch.float32, device=dev)
        tl = types.SimpleNamespace(impl=timpl, kv_cache=kv_tensor(L, nblk[kind], layout, dev),
                                   kv_sharing_target_layer_name=None, _k_scale=one, _v_scale=one)
        ctx[tname] = tl
        drafts = []
        for i in range(L["n_draft"]):
            dimpl = TritonAttentionImpl(H, L["d"], 1.0, L["kvh"], None, L["window"], "auto",
                                        kv_sharing_target_layer_name=tname)
            dl = types.SimpleNamespace(impl=dimpl, kv_sharing_target_layer_name=tname, _k_scale=one, _v_scale=one,
                                       _q_scale=one, _k_scale_float=1.0, _v_scale_float=1.0)
            ctx[f"draft.{kind}.{i}"] = dl
            drafts.append(dl)
        info[kind] = (tl, drafts)
    runner = types.SimpleNamespace(compilation_config=types.SimpleNamespace(static_forward_context=ctx),
                                   max_num_reqs=max_reqs)
    return runner, info


def metadata(qlens, seqs, bt, dev, H, D, max_tokens):
    T = sum(qlens)
    cu = torch.tensor([0] + list(torch.tensor(qlens).cumsum(0).tolist()), dtype=torch.int32, device=dev)
    segs = 16
    return types.SimpleNamespace(
        num_actual_tokens=T, max_query_len=max(qlens), query_start_loc=cu, max_seq_len=max(seqs),
        seq_lens=torch.tensor(seqs, dtype=torch.int32, device=dev), block_table=bt, slot_mapping=None,
        seq_threshold_3D=1 << 20, num_par_softmax_segments=segs,
        softmax_segm_output=torch.empty((max_tokens, H, segs, D), dtype=torch.float32, device=dev),
        softmax_segm_max=torch.empty((max_tokens, H, segs), dtype=torch.float32, device=dev),
        softmax_segm_expsum=torch.empty((max_tokens, H, segs), dtype=torch.float32, device=dev),
        causal=True, scheduler_metadata=None, mm_prefix_range=None, mm_prefix_range_tensor=None,
        rswa_prefix_lens=None, rswa_window=None)


def main() -> int:
    dev = torch.device("cuda")
    os.environ["G4_DRAFT_KV_FP8"] = "all"
    os.environ["G4_DRAFT_ATTN_FP8"] = "1"
    P = load("g4_draft_kv_fp8_check", REPO / "src" / "g4bench" / "patches" / "draft_kv_fp8.py")
    DA = load("g4_dfa_check_ref", REPO / "src" / "g4bench" / "patches" / "draft_attn_fp8_rt.py")
    from vllm.v1.attention.ops.triton_unified_attention import KVQuantMode

    res = {"gpu": torch.cuda.get_device_name(), "cases": [], "fallback": [], "setup": {}}
    fails = []
    max_reqs = 128
    for layout in ("hnd", "nhd"):
        nblk = {"sliding": 64 * 100 + 1, "full": 64 * 60 + 1}
        t = time.time()
        runner, info = build(layout, dev, max_reqs, nblk)
        P.setup(runner)
        res["setup"][layout] = round(time.time() - t, 1)
        for kind, (tl, drafts) in info.items():
            L = LAYERS[kind]
            sh = tl._g4_dkv_shadow
            sk, sv = sh.transpose(1, 2).split(L["d"], dim=-1)
            torch.manual_seed(1)
            sh.copy_(torch.randn(sh.shape, device=dev, dtype=torch.bfloat16).to(FP8))
            # (requests, q-len pattern, padded trailing requests)
            for R, qpat, npad in ((16, "1", 0), (64, "1", 0), (8, "1", 0), (32, "1", 0), (16, "2-8", 0),
                                  (64, "2-8", 0), (16, "1", 3), (64, "1-4", 5)):
                real = R - npad
                qlens = [1] * real if qpat == "1" else \
                    [(2 + (r % 7)) if qpat == "2-8" else (1 + r % 4) for r in range(real)]
                ctx_max = 3000 if kind == "full" else 1600
                seqs = [max(q + 1, ctx_max - (r * 97) % (ctx_max - 20)) for r, q in enumerate(qlens)]
                seqs[0] = qlens[0] + 3  # a very short request
                qlens += [0] * npad
                seqs += [0] * npad
                per = -(-max(seqs) // L["bs"])
                perm = torch.randperm(nblk[kind] - 1, device=dev)[: R * per].to(torch.int32) + 1
                bt = torch.zeros((R + 7, per + 3), dtype=torch.int32, device=dev)  # persistent-buffer-like extra rows
                bt[:R, :per] = perm.view(R, per)
                T = sum(qlens)
                Tpad = T + 5
                md = metadata(qlens, seqs, bt, dev, H, L["d"], Tpad)
                q = (torch.randn((Tpad, H, L["d"]), device=dev) * 0.1).to(torch.bfloat16)
                for di, dl in enumerate(drafts):
                    dimpl = dl.impl
                    row = {"layout": layout, "kind": kind, "draft_layer": di, "R": R, "q": qpat, "pad": npad,
                           "max_q": md.max_query_len}

                    def ours(out):
                        return dimpl.forward(dl, q, None, None, tl.kv_cache, md, out)

                    def upstream(out):
                        dimpl._kv_quant_mode = KVQuantMode.FP8_PER_TENSOR
                        try:
                            return dimpl._g4_dkv_orig_fwd(dl, q, None, None, sh, md, out)
                        finally:
                            dimpl._kv_quant_mode = dimpl._g4_dkv_base_mode

                    try:
                        o1 = torch.full((Tpad, H, L["d"]), 7.0, dtype=torch.bfloat16, device=dev)
                        o2 = o1.clone()
                        ours(o1)
                        upstream(o2)
                        torch.cuda.synchronize()
                        ref = DA.reference_attention(q[:T], sk, sv, bt[:R], md.seq_lens, md.query_start_loc,
                                                     L["window"] or 0, 1.0)
                        row["err_vs_upstream"] = float((o1[:T].float() - o2[:T].float()).abs().max())
                        row["err_ref"] = float((o1[:T].float() - ref).abs().max())
                        row["upstream_err_ref"] = float((o2[:T].float() - ref).abs().max())
                        row["pad_rows_untouched"] = bool((o1[T:] == 7.0).all())
                        # CUDA graph: capture, then change q and seq_lens in place, replay, compare with eager
                        og = torch.full_like(o1, 7.0)
                        s = torch.cuda.Stream()
                        s.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(s):
                            ours(og)
                        torch.cuda.current_stream().wait_stream(s)
                        gr = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(gr):
                            ours(og)
                        q.copy_((torch.randn_like(q, dtype=torch.float32) * 0.1).to(torch.bfloat16))
                        new = [max(ql + 1, sq - 37) if ql else 0 for ql, sq in zip(qlens, seqs)]
                        md.seq_lens.copy_(torch.tensor(new, dtype=torch.int32, device=dev))
                        og.fill_(7.0)
                        gr.replay()
                        oe = torch.full_like(o1, 7.0)
                        ours(oe)
                        ou = torch.full_like(o1, 7.0)
                        upstream(ou)
                        torch.cuda.synchronize()
                        row["graph_bitwise_vs_eager"] = bool(torch.equal(og, oe))
                        row["graph_err_vs_upstream"] = float((og[:T].float() - ou[:T].float()).abs().max())
                        # timing: one call per replay, ours vs upstream (L2-warm, standalone)
                        gu = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(gu):
                            upstream(ou)
                        for name, gg in (("ours_us", gr), ("upstream_us", gu)):
                            gg.replay()
                            torch.cuda.synchronize()
                            st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            st.record()
                            for _ in range(50):
                                gg.replay()
                            en.record()
                            torch.cuda.synchronize()
                            row[name] = round(st.elapsed_time(en) * 1000 / 50, 2)
                        md.seq_lens.copy_(torch.tensor(seqs, dtype=torch.int32, device=dev))
                        del gr, gu
                        ok = (row["err_vs_upstream"] <= TOL and row["graph_err_vs_upstream"] <= TOL
                              and row["pad_rows_untouched"] and row["graph_bitwise_vs_eager"])
                    except Exception as e:  # noqa: BLE001
                        row["error"] = repr(e)[:400]
                        ok = False
                    row["ok"] = ok
                    if not ok:
                        fails.append(row)
                    log({"case": row})
                    res["cases"].append(row)
                    if di >= 1 and kind == "sliding" and R not in (32, 64):
                        break  # reverse-walk layer only matters where pick_config alternates
            # fallback: q_len 9 and 4 requests must be bitwise upstream (wrapper does not take our path)
            for R, ql in ((16, 9), (4, 1)):
                qlens = [ql] * R
                seqs = [1200] * R
                per = -(-max(seqs) // L["bs"])
                bt = (torch.randperm(nblk[kind] - 1, device=dev)[: R * per].to(torch.int32) + 1).view(R, per)
                T = sum(qlens)
                md = metadata(qlens, seqs, bt, dev, H, L["d"], T)
                q = (torch.randn((T, H, L["d"]), device=dev) * 0.1).to(torch.bfloat16)
                dl = drafts[0]
                o1 = torch.empty((T, H, L["d"]), dtype=torch.bfloat16, device=dev)
                o2 = torch.empty_like(o1)
                row = {"layout": layout, "kind": kind, "R": R, "q_len": ql}
                try:
                    dl.impl.forward(dl, q, None, None, tl.kv_cache, md, o1)
                    # q_len > 8 and < min_reqs requests: the wrapper keeps upstream on the BF16 cache
                    dl.impl._g4_dkv_orig_fwd(dl, q, None, None, tl.kv_cache, md, o2)
                    torch.cuda.synchronize()
                    row["bitwise_upstream"] = bool(torch.equal(o1, o2))
                except Exception as e:  # noqa: BLE001
                    row["error"] = repr(e)[:400]
                    row["bitwise_upstream"] = False
                if not row["bitwise_upstream"]:
                    fails.append(row)
                log({"fallback": row})
                res["fallback"].append(row)
        del runner, info
        torch.cuda.empty_cache()
    res["n_cases"] = len(res["cases"])
    res["n_fail"] = len(fails)
    res["wall_s"] = round(time.time() - T0, 1)
    log({"summary": {"cases": res["n_cases"], "fails": res["n_fail"], "setup_s": res["setup"]}})
    json.dump(res, open(os.path.join(os.environ.get("G4_OUT_DIR", "."), "draft_attn_fp8_patch_check.json"), "w"),
              indent=1)
    return 1 if fails else 0


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
