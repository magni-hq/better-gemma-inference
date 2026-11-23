"""Kernel lab: L2 reuse of the shared target KV across the draft's sequential attention calls (one draft step).

Run on Modal inside the pinned vLLM image:
    g4bench modal script --path kernels/draft_attn_l2_bench.py --execute [-- --batches 16,64 --passes 10,4]
The Gemma 4 12B MTP draft has 4 layers (sliding, sliding, sliding, global) that all read the target's LAST sliding
(resp. global) layer KV, and runs P passes per engine step: 3P sliding attention calls over the SAME KV with
different queries, separated by the draft's linears (weight streams) and, per pass, the INT4 head scan (128 MB).
At 64 requests one sliding layer's window KV is 64 x 1024 x 8 KB = 512 MB (4 x L2), at 16 requests 128 MB (= L2).
This bench replays one draft step as a CUDA graph of vLLM's own ``unified_attention`` (same arguments as
TritonAttentionImpl.forward) interleaved with Triton weight-stream readers of the draft's byte sizes, and times:
  base      as served
  rev       every other sliding call walks the requests in reverse (same programs, mirrored order: the end of the
            previous call's KV is still in L2); bitwise-identical outputs
  el        K/V tile loads with eviction_policy="evict_last" (patched copy of the kernel module)
  ef        weight streams with eviction_policy="evict_first" (the W8A16 / head-scan Triton kernels can do this)
  combos    el+rev, el+ef, el+ef+rev
  fp8       K/V read from an FP8 e4m3 copy (per-tensor scale 1): the bytes floor of a draft-only FP8 KV shadow
Per variant: step time, attention time (step minus the weights-only graph), us per attention call.
Writes $G4_OUT_DIR/draft_attn_l2_bench.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import re
import sys
import tempfile

import torch
import triton
import triton.language as tl


@triton.jit
def _stream_default(w_ptr, out_ptr, n, PER: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(0, PER, BLOCK):
        offs = pid * PER + i + tl.arange(0, BLOCK)
        acc += tl.load(w_ptr + offs, mask=offs < n, other=0.0).to(tl.float32)
    tl.store(out_ptr + pid, tl.sum(acc))


@triton.jit
def _stream_ef(w_ptr, out_ptr, n, PER: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(0, PER, BLOCK):
        offs = pid * PER + i + tl.arange(0, BLOCK)
        acc += tl.load(w_ptr + offs, mask=offs < n, other=0.0, eviction_policy="evict_first").to(tl.float32)
    tl.store(out_ptr + pid, tl.sum(acc))


def stream_call(w, out, ef):
    n = w.numel()
    per = 1 << 16
    grid = (triton.cdiv(n, per),)
    k = _stream_ef if ef else _stream_default

    def f():
        k[grid](w, out, n, PER=per, BLOCK=1024, num_warps=4)
    return f


def patched_module():
    """Copy of triton_unified_attention with evict_last on the pointer-path K/V tile loads."""
    from vllm.v1.attention.ops import triton_unified_attention as tua
    src = inspect.getsource(tua)
    n0 = len(src)
    src, nk = re.subn(r"(K_load = tl\.load\(\s*key_cache_ptr \+ k_offset,\s*mask=[^\n]*\n\s*other=0\.0,)",
                      r'\1 eviction_policy="evict_last",', src)
    src, nv = re.subn(r"(V_load = tl\.load\(\s*value_cache_ptr \+ v_offset,\s*mask=[^\n]*\n\s*other=0\.0,)",
                      r'\1 eviction_policy="evict_last",', src)
    d = tempfile.mkdtemp()
    p = os.path.join(d, "tua_el.py")
    open(p, "w").write(src)
    spec = importlib.util.spec_from_file_location("tua_el", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules["tua_el"] = m
    spec.loader.exec_module(m)
    return m, nk, nv, n0


def time_graph(calls, reps=20):
    for f in calls:
        f()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for f in calls:
            f()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in calls:
            f()
    g.replay()
    torch.cuda.synchronize()
    best = []
    for _ in range(3):
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(reps):
            g.replay()
        en.record()
        torch.cuda.synchronize()
        best.append(st.elapsed_time(en) * 1000.0 / reps)
    del g
    return min(best)


class Layer:
    """One target layer's paged K|V (vLLM Triton layout: (blocks, kv_heads, block_size, 2*hd), K/V views)."""

    def __init__(self, B, seq, kvh, d, bs, dev, fp8):
        nblk = triton.cdiv(seq, bs)
        perm = torch.randperm(B * nblk * 2, device=dev)[: B * nblk].to(torch.int32)  # scattered blocks, 2x pool
        pool = torch.empty((B * nblk * 2, kvh, bs, 2 * d), dtype=torch.bfloat16, device=dev)
        pool.normal_()
        if fp8:
            pool = pool.to(torch.float8_e4m3fn)
        self.pool = pool
        kv = pool.transpose(1, 2)
        self.k, self.v = kv.split(d, dim=-1)
        self.bt = perm.view(B, nblk)
        self.bt_rev = self.bt.flip(0).contiguous()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="16,64")
    ap.add_argument("--passes", default="10,4")
    ap.add_argument("--seq", type=int, default=1536)
    ap.add_argument("--layer-mb", type=float, default=0.0, help="weight MB per draft layer (0: 66 BF16 above 32 rows, 33 FP8 at <= 32)")
    ap.add_argument("--head-mb", type=float, default=132.0)
    ap.add_argument("--compile-check", action="store_true")
    a = ap.parse_args(argv)
    dev = torch.device("cuda")
    from vllm.v1.attention.ops import triton_unified_attention as tua
    try:
        el, nk, nv, _ = patched_module()
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"evict_last_patch_failed": repr(e)[:300]}), flush=True)
        el, nk, nv = tua, -1, -1
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "evict_last_subs": [nk, nv],
                      "l2_mb": torch.cuda.get_device_properties(0).L2_cache_size / 2**20,
                      "kv_modes": list(tua.KVQuantMode.__members__)}), flush=True)
    fp8_mode = tua.KVQuantMode.FP8_PER_TENSOR
    if a.compile_check:
        # FP8-KV unified attention variants the draft can hit in serving: sliding 2D / 3D (5-8 requests), full 3D
        for kvh, d, B, win, three, ql in ((8, 256, 8, 1024, True, 1), (8, 256, 16, 1024, False, 1),
                                          (1, 512, 8, 0, True, 1), (1, 512, 64, 0, True, 1), (1, 512, 64, 0, False, 1),
                                          (8, 256, 16, 1024, False, 4), (1, 512, 16, 0, False, 4)):
            L = Layer(B, a.seq, kvh, d, 16, dev, True)
            q = torch.randn(B * ql, 16, d, device=dev).to(torch.bfloat16)
            o = torch.empty_like(q)
            cu = torch.arange(B + 1, dtype=torch.int32, device=dev) * ql
            sl = torch.full((B,), a.seq, dtype=torch.int32, device=dev)
            kd = torch.ones(1, dtype=torch.float32, device=dev).expand(B, kvh)
            kw = {}
            if three:
                dp = triton.next_power_of_2(d)
                kw = dict(seq_threshold_3D=1 << 30, num_par_softmax_segments=16,
                          softmax_segm_output=torch.empty((B * ql, 16, 16, dp), dtype=torch.float32, device=dev),
                          softmax_segm_max=torch.empty((B * ql, 16, 16), dtype=torch.float32, device=dev),
                          softmax_segm_expsum=torch.empty((B * ql, 16, 16), dtype=torch.float32, device=dev))
            try:
                tua.unified_attention(q=q, k=L.k, v=L.v, out=o, cu_seqlens_q=cu, max_seqlen_q=ql, seqused_k=sl,
                                      max_seqlen_k=a.seq, softmax_scale=1.0, causal=True,
                                      window_size=(win - 1, 0) if win else (-1, -1), block_table=L.bt, softcap=0,
                                      q_descale=None, k_descale=kd, v_descale=kd, kv_quant_mode=fp8_mode, **kw)
                torch.cuda.synchronize()
                res = "ok"
            except Exception as e:  # noqa: BLE001
                res = repr(e)[:160]
            print(json.dumps({"compile_check": {"head_dim": d, "B": B, "3d": three, "q_len": ql, "result": res}}), flush=True)
        return 0
    rows = []
    for B, P in zip(map(int, a.batches.split(",")), map(int, a.passes.split(","))):
        torch.manual_seed(0)
        bs = 16
        S = {False: Layer(B, a.seq, 8, 256, bs, dev, False), True: Layer(B, a.seq, 8, 256, bs, dev, True)}
        G = Layer(B, a.seq, 1, 512, bs, dev, False)
        qs = (torch.randn(B, 16, 256, device=dev) * 0.125).to(torch.bfloat16)
        qg = (torch.randn(B, 16, 512, device=dev) * 0.09).to(torch.bfloat16)
        qs_rev = qs.flip(0).contiguous()
        os_, og = torch.empty_like(qs), torch.empty_like(qg)
        cu = torch.arange(B + 1, dtype=torch.int32, device=dev)
        sl = torch.full((B,), a.seq, dtype=torch.int32, device=dev)
        one = torch.ones(1, dtype=torch.float32, device=dev)
        kd8 = one.expand(B, 8)
        kd1 = one.expand(B, 1)
        segs = 16
        so = torch.empty((B, 16, segs, 512), dtype=torch.float32, device=dev)
        sm = torch.empty((B, 16, segs), dtype=torch.float32, device=dev)
        se = torch.empty((B, 16, segs), dtype=torch.float32, device=dev)
        lmb = a.layer_mb or (66.0 if B > 32 else 33.0)
        wl = torch.randn(int(lmb * 2**20 / 2), device=dev, dtype=torch.bfloat16)
        wh = torch.randn(int(a.head_mb * 2**20 / 2), device=dev, dtype=torch.bfloat16)
        wout = torch.empty(1 << 16, device=dev, dtype=torch.float32)

        def sliding(mod, fp8, rev):
            L = S[fp8]
            q, bt = (qs_rev, L.bt_rev) if rev else (qs, L.bt)
            kw = dict(kv_quant_mode=fp8_mode) if fp8 else {}

            def f():
                mod.unified_attention(q=q, k=L.k, v=L.v, out=os_, cu_seqlens_q=cu, max_seqlen_q=1, seqused_k=sl,
                                      max_seqlen_k=a.seq, softmax_scale=1.0, causal=True, window_size=(1023, 0),
                                      block_table=bt, softcap=0, q_descale=None, k_descale=kd8, v_descale=kd8, **kw)
            return f

        def glob_(mod):
            def f():
                mod.unified_attention(q=qg, k=G.k, v=G.v, out=og, cu_seqlens_q=cu, max_seqlen_q=1, seqused_k=sl,
                                      max_seqlen_k=a.seq, softmax_scale=1.0, causal=True, window_size=(-1, -1),
                                      block_table=G.bt, softcap=0, q_descale=None, k_descale=kd1, v_descale=kd1,
                                      seq_threshold_3D=1 << 30, num_par_softmax_segments=segs,
                                      softmax_segm_output=so, softmax_segm_max=sm, softmax_segm_expsum=se)
            return f

        def step(mod, fp8=False, rev=False, ef=False, attn=True, weights=True):
            calls, k = [], 0
            for _ in range(P):
                for li in range(4):
                    if attn:
                        if li < 3:
                            calls.append(sliding(mod, fp8, rev and k % 2 == 1))
                            k += 1
                        else:
                            calls.append(glob_(mod))
                    if weights:
                        calls.append(stream_call(wl, wout, ef))
                if weights:
                    calls.append(stream_call(wh, wout, ef))
            return calls

        # bitwise check: rev and evict_last give the same outputs as base
        sliding(tua, False, False)()
        ref = os_.clone()
        sliding(tua, False, True)()
        same_rev = bool(torch.equal(ref, os_.flip(0)))
        sliding(el, False, False)()
        same_el = bool(torch.equal(ref, os_))
        sliding(tua, True, False)()
        fp8_err = float((os_.float() - ref.float()).abs().max())
        w_only = time_graph(step(tua, attn=False))
        w_only_ef = time_graph(step(tua, attn=False, ef=True))
        attn_only = time_graph(step(tua, weights=False))
        attn_only_el_rev = time_graph(step(el, rev=True, weights=False))
        r = {"B": B, "passes": P, "layer_mb": lmb, "kv_mb_sliding": B * 1024 * 8 / 1024, "same_rev": same_rev,
             "same_el": same_el, "fp8_maxerr_vs_bf16": fp8_err, "weights_only_us": round(w_only, 1),
             "weights_only_ef_us": round(w_only_ef, 1), "attn_only_us": round(attn_only, 1),
             "attn_only_el_rev_us": round(attn_only_el_rev, 1)}
        for name, kw in [("base", dict(mod=tua)), ("rev", dict(mod=tua, rev=True)), ("el", dict(mod=el)),
                         ("el+rev", dict(mod=el, rev=True)), ("ef", dict(mod=tua, ef=True)),
                         ("el+ef", dict(mod=el, ef=True)), ("el+ef+rev", dict(mod=el, ef=True, rev=True)),
                         ("fp8", dict(mod=tua, fp8=True)), ("fp8+el+ef+rev", dict(mod=el, fp8=True, ef=True, rev=True))]:
            t = time_graph(step(**kw))
            wo = w_only_ef if kw.get("ef") else w_only
            r[name] = {"step_us": round(t, 1), "attn_us": round(t - wo, 1), "us_per_call": round((t - wo) / (4 * P), 1)}
        print(json.dumps(r), flush=True)
        rows.append(r)
        del S, G
        torch.cuda.empty_cache()
    out = os.environ.get("G4_OUT_DIR", ".")
    json.dump(rows, open(os.path.join(out, "draft_attn_l2_bench.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
