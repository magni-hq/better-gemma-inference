"""GPU check: prefill_attn_g4 with G4_PFA_REST_TVA=1 (mixed-step rest on the tva kernel) vs the served path.

Run on Modal inside the pinned vLLM image:
    g4bench modal script --path kernels/pfa_rest_tva_check.py --execute [-- --sets 3]
The script image is the stock vLLM image, so it patches ``vllm/v1/attention/backends/triton_attn.py``'s text itself
(prefill_attn_g4.patch_text, runtime = this repo's src/g4bench/patches/prefill_attn_g4.py) and execs it as a
separate module; the stock module stays the upstream reference. Env as the lead: G4_PREFILL_ATTN=1, MIN_Q 16, the
lead's v4 prefill variants; vLLM's MAX_3D_QUERY_LEN set to 16 (max3d_qlen) and seq_threshold_3D 192 (full) / 32
(sliding) with 16 softmax segments (splitk_per_group as served), so the flag-off rest takes the served 3D call.

Layers as served: sliding (8 KV heads x 256, window 1024, block 16) and full (1 KV head x 512, block 64), 16 q heads,
scale 1, BF16 cache [pages, KVH, block, K|V], pages scattered (random permutation). Per case (layer x mixed batch:
R rest requests with q_len 1..11 at contexts 1K-9K + one prefill chunk of 512-8000 rows, fresh or with context), the
real patched ``TritonAttentionImpl.forward`` runs with the flag on ("on") and off ("off", the served lead), and the
stock forward runs the whole batch ("up"); rest rows are compared with each other and with an fp32 reference,
prefill rows on vs off must be bitwise equal, padded rows untouched. Fallback cases (3 rest requests < min 4; a tree
step: G4_TREE_BUDGETS set without a bound tree runtime) must equal "off" bitwise. Timing (CUDA-graph replay, rotating
over --sets disjoint page sets so the KV reads come from DRAM): the rest attention alone, tva (run_rest_tva) vs
the unified_attention prefix call the patched forward makes; plus eager whole-forward per layer on vs off.
Writes $G4_OUT_DIR/pfa_rest_tva_check.json; exit 1 on any failure.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import pathlib
import sys
import time
import types

REPO = pathlib.Path(__file__).resolve().parents[1]
HERE = pathlib.Path(__file__).resolve().parent
RT_PATH = REPO / "src" / "g4bench" / "patches" / "prefill_attn_g4.py"
os.environ.update({"G4_PREFILL_ATTN": "1", "G4_PREFILL_ATTN_MIN_Q": "16", "G4_PFA_REST_TVA": "1",
                   "G4_PREFILL_ATTN_GLOBAL": "v4:cs_m64_n64_c64_w4x2_s3",
                   "G4_PREFILL_ATTN_SLIDING": "v4:cs_m64_n32_c64_w4x1_s4", "G4_MAX_3D_QLEN": "16"})
os.environ.pop("G4_TREE_BUDGETS", None)

import torch  # noqa: E402

sys.path.insert(0, str(HERE))
from tree_verify_attn_bench import time_calls  # noqa: E402

T0 = time.time()
H = 16
LAYERS = {"sliding": dict(kvh=8, d=256, bs=16, window=1024, thr=32, count=40),
          "full": dict(kvh=1, d=512, bs=64, window=0, thr=192, count=8)}
SEGS = 16
TOL = 1e-2   # vs the fp32 reference; ours vs the served path: max(TOL, 2 BF16 ulps at the reference's max |value|)
SENT = 7.0


def log(obj):
    print(json.dumps({"t": round(time.time() - T0, 1), **obj}, default=str), flush=True)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def patched_backend(P):
    """The stock triton_attn module and a copy of it with prefill_attn_g4's text patch, exec'd as its own module."""
    import vllm.v1.attention.backends.triton_attn as up
    from vllm.v1.attention.ops import triton_unified_attention as tua

    tua.MAX_3D_QUERY_LEN = 16
    src = pathlib.Path(up.__file__).read_text(encoding="utf-8")
    text, changed = P.patch_text(src, str(RT_PATH))
    assert changed
    name = "vllm.v1.attention.backends.triton_attn_g4check"
    mod = types.ModuleType(name)
    mod.__file__ = str(pathlib.Path(up.__file__).with_name("triton_attn_g4check.py"))
    mod.__package__ = "vllm.v1.attention.backends"
    sys.modules[name] = mod
    try:
        exec(compile(text, mod.__file__, "exec"), mod.__dict__)  # noqa: S102 - our patch of the installed file
    except Exception as e:  # noqa: BLE001 - e.g. a registry refusing a second class: emulate the patched forward
        log({"patched_module_exec_failed": repr(e)[:400], "using": "emulated patched forward"})
        sys.modules.pop(name, None)
        mod = None
    return up, mod, tua


def emulated_forward(P, tua, impl, b, md, out):
    """The patched forward's attention part (prefill_attn_g4.FORWARD_NEW + the unified_attention call) on the stock
    impl, used only when the patched module cannot be exec'd."""
    L = b.L
    W = L["window"]
    rest = P.run_prefill(impl, b.q, b.kc, b.vc, out, md, None)
    n_tok, cu, sl, bt, mq = b.T, md.query_start_loc, md.seq_lens, md.block_table, md.max_query_len
    if rest is not None:
        if rest.num_reqs == 0:
            return out
        n_tok, cu, sl, bt, mq = (rest.num_tokens, cu[:rest.num_reqs + 1], sl[:rest.num_reqs], bt[:rest.num_reqs],
                                 rest.max_query_len)
    kd = torch.ones(1, dtype=torch.float32, device=b.q.device).expand(int(sl.shape[0]), L["kvh"])
    tua.unified_attention(
        q=b.q[:n_tok], k=b.kc, v=b.vc, out=out[:n_tok], cu_seqlens_q=cu, max_seqlen_q=mq, seqused_k=sl,
        max_seqlen_k=md.max_seq_len, softmax_scale=1.0, causal=True, window_size=(W - 1, 0) if W else (-1, -1),
        block_table=bt, softcap=0, q_descale=None, k_descale=kd, v_descale=kd, seq_threshold_3D=md.seq_threshold_3D,
        num_par_softmax_segments=md.num_par_softmax_segments, softmax_segm_output=md.softmax_segm_output,
        softmax_segm_max=md.softmax_segm_max, softmax_segm_expsum=md.softmax_segm_expsum)
    return out


def cdiv(a, b):
    return -(-a // b)


class Batch:
    """One mixed batch: rest requests (ctx, q) then one prefill chunk (ctx, q), over `sets` disjoint page sets."""

    def __init__(self, kind, rest, prefill, sets, dev, seed):
        L = LAYERS[kind]
        self.kind, self.L = kind, L
        bs, kvh, d, W = L["bs"], L["kvh"], L["d"], L["window"]
        self.ctx_q = list(rest) + [prefill]
        self.R = len(rest)
        self.qlens = [q for _, q in self.ctx_q]
        self.seqs = [c + q for c, q in self.ctx_q]
        self.T = sum(self.qlens)
        self.Tpad = self.T + 5
        g = torch.Generator(device="cpu").manual_seed(seed)
        nblk = [cdiv(s, bs) for s in self.seqs]
        width = max(nblk) + 3
        need = []
        for (c, q), s, nb in zip(self.ctx_q, self.seqs, nblk):
            first = max(0, (c - W) // bs) if W else 0   # sliding: pages before the window are freed (page 0)
            need.append((first, nb))
        per_set = sum(b - a for a, b in need)
        perm = (torch.randperm(per_set * sets, generator=g) + 1).to(torch.int32)
        self.bts = []
        i = 0
        for _ in range(sets):
            t = torch.zeros((len(self.seqs) + 2, width), dtype=torch.int32)  # persistent-buffer-like extra rows
            for r, (a, b) in enumerate(need):
                t[r, a:b] = perm[i:i + b - a]
                i += b - a
            self.bts.append(t.to(dev))
        self.kv = torch.empty((per_set * sets + 1, kvh, bs, 2 * d), dtype=torch.bfloat16, device=dev)
        torch.manual_seed(seed)
        flat = self.kv.view(-1)
        for o in range(0, flat.numel(), 1 << 26):
            m = min(1 << 26, flat.numel() - o)
            flat[o:o + m] = torch.randn(m, device=dev, dtype=torch.bfloat16)
        self.kc, self.vc = self.kv.transpose(1, 2).split(d, dim=-1)
        self.q = (torch.randn(self.Tpad, H, d, device=dev) * (2.0 / math.sqrt(d))).to(torch.bfloat16)
        self.cu = torch.tensor([0] + torch.tensor(self.qlens).cumsum(0).tolist(), dtype=torch.int32, device=dev)
        self.sl = torch.tensor(self.seqs, dtype=torch.int32, device=dev)
        self.rest_tokens = int(self.cu[self.R])
        self.kv_mb = round(sum(min(s, W + q) if W else s for s, q in zip(self.seqs[:self.R], self.qlens[:self.R]))
                           * kvh * d * 4 / 1e6, 1)

    def md(self, P, s=0):
        segs, d = SEGS, self.L["d"]
        rows = 256
        dev = self.q.device
        m = types.SimpleNamespace(
            num_actual_tokens=self.T, max_query_len=max(self.qlens), query_start_loc=self.cu,
            max_seq_len=max(self.seqs), seq_lens=self.sl, block_table=self.bts[s], slot_mapping=None,
            seq_threshold_3D=self.L["thr"], num_par_softmax_segments=segs,
            softmax_segm_output=torch.empty((rows, H, segs, d), dtype=torch.float32, device=dev),
            softmax_segm_max=torch.empty((rows, H, segs), dtype=torch.float32, device=dev),
            softmax_segm_expsum=torch.empty((rows, H, segs), dtype=torch.float32, device=dev),
            causal=True, scheduler_metadata=None, mm_prefix_range=None, mm_prefix_range_tensor=None,
            rswa_prefix_lens=None, rswa_window=None, g4_pfa=None)
        m.g4_pfa = P.plan_from_query_start_loc(self.cu.tolist(), len(self.seqs), self.T, max(self.qlens))
        return m

    def reference_rest(self, s=0):
        """fp32 attention of the rest rows (chain semantics: row i of request r at seq - q + i)."""
        L, bs, G = self.L, self.L["bs"], H // self.L["kvh"]
        bt = self.bts[s]
        out = torch.zeros((self.rest_tokens, H, L["d"]), dtype=torch.float32, device=self.q.device)
        for r in range(self.R):
            sl, ql = self.seqs[r], self.qlens[r]
            pages = bt[r, :cdiv(sl, bs)].long()
            k = self.kc[pages].reshape(-1, L["kvh"], L["d"])[:sl].float().repeat_interleave(G, dim=1)
            v = self.vc[pages].reshape(-1, L["kvh"], L["d"])[:sl].float().repeat_interleave(G, dim=1)
            a = int(self.cu[r])
            sc = torch.einsum("thd,shd->hts", self.q[a:a + ql].float(), k)
            qpos = (sl - ql) + torch.arange(ql, device=k.device)
            kpos = torch.arange(sl, device=k.device)
            msk = kpos[None, :] <= qpos[:, None]
            if L["window"]:
                msk &= (qpos[:, None] - kpos[None, :]) < L["window"]
            out[a:a + ql] = torch.einsum("hts,shd->thd", torch.softmax(sc.masked_fill(~msk[None], float("-inf")),
                                                                         dim=-1), v)
        return out


def make_impls(up, pm, kind, dev):
    L = LAYERS[kind]
    w = L["window"] or None
    one = torch.ones((), dtype=torch.float32, device=dev)
    impls = {}
    for tag, mod in (("up", up), ("pat", pm or up)):
        impl = mod.TritonAttentionImpl(H, L["d"], 1.0, L["kvh"], None, w, "auto")
        layer = types.SimpleNamespace(impl=impl, kv_sharing_target_layer_name=None, _k_scale=one, _v_scale=one,
                                      _q_scale=one, _k_scale_float=1.0, _v_scale_float=1.0, _q_scale_float=1.0)
        impls[tag] = (impl, layer)
    return impls


def err(a, b):
    return float((a.float() - b.float()).abs().max())


EMU = {}   # {"tua": module} when the patched module could not be exec'd


def forward(impl, layer, b, md, out, P, patched=True):
    if patched and EMU:
        return emulated_forward(P, EMU["tua"], impl, b, md, out)
    return impl.forward(layer, b.q, None, None, b.kv, md, out)


def run_forward(impl, layer, b, md, rest_tva, P, patched=True):
    P.REST_TVA = rest_tva
    out = torch.full((b.Tpad, H, b.L["d"]), SENT, dtype=torch.bfloat16, device=b.q.device)
    forward(impl, layer, b, md, out, P, patched)
    return out


def check_case(P, up, pm, tua, kind, name, rest, prefill, args, dev, seed, timing=True):
    b = Batch(kind, rest, prefill, args.sets, dev, seed)
    impls = make_impls(up, pm, kind, dev)
    md = b.md(P)
    row = {"kind": kind, "case": name, "R": b.R, "rest_q": b.qlens[:b.R], "rest_ctx": [c for c, _ in rest],
           "prefill": prefill, "rest_tokens": b.rest_tokens, "rest_kv_mb": b.kv_mb, "plan": repr(md.g4_pfa)}
    pimpl, player = impls["pat"]
    uimpl, ulayer = impls["up"]
    on = run_forward(pimpl, player, b, md, True, P)
    off = run_forward(pimpl, player, b, md, False, P)
    upo = run_forward(uimpl, ulayer, b, md, True, P, patched=False)
    on2 = run_forward(pimpl, player, b, md, True, P)
    torch.cuda.synchronize()
    ref = b.reference_rest(0)
    rt = b.rest_tokens
    row.update({
        "on_vs_off": err(on[:rt], off[:rt]), "on_vs_up": err(on[:rt], upo[:rt]), "on_vs_fp32": err(on[:rt], ref),
        "off_vs_fp32": err(off[:rt], ref), "up_vs_fp32": err(upo[:rt], ref),
        "ref_absmax": float(ref.abs().max()), "bf16_rounding_of_ref": err(ref.to(torch.bfloat16), ref),
        "prefill_rows_on_eq_off": bool(torch.equal(on[rt:b.T], off[rt:b.T])),
        "prefill_on_vs_up": err(on[rt:b.T], upo[rt:b.T]),
        "pad_rows_untouched": bool((on[b.T:] == SENT).all()), "nan": int(torch.isnan(on[:b.T]).sum()),
        "repeat_bitwise": bool(torch.equal(on, on2)),
        "rest_changed_vs_off": not bool(torch.equal(on[:rt], off[:rt])),
    })
    # two outputs each rounded to BF16 may differ by one BF16 ulp at the largest |value| (2^(e-7), e = exponent)
    row["bf16_ulp_at_absmax"] = 2.0 ** (math.floor(math.log2(max(row["ref_absmax"], 1e-30))) - 7)
    tol_pair = max(TOL, 2.0 * row["bf16_ulp_at_absmax"])
    row["ok"] = (row["on_vs_fp32"] <= TOL and row["on_vs_off"] <= tol_pair and row["prefill_rows_on_eq_off"]
                 and row["pad_rows_untouched"] and row["nan"] == 0 and row["repeat_bitwise"]
                 and row["on_vs_fp32"] <= max(2.0 * row["off_vs_fp32"], 4.0 * row["bf16_rounding_of_ref"], 2e-3))
    if expect_fallback(name):
        row["ok"] = bool(torch.equal(on, off))
        row["fallback_bitwise_off"] = row["ok"]
    elif not row["rest_changed_vs_off"]:
        row["ok"] = False
        row["why"] = "tva path did not run (rest rows bitwise equal to the flag-off path)"
    if timing and not expect_fallback(name):
        row.update(time_rest(P, tua, pimpl, b, args))
        row.update(time_forward(pimpl, player, b, P, args))
    del b, impls, on, off, upo, on2, ref
    torch.cuda.empty_cache()
    return row


def expect_fallback(name):
    return name.startswith("fallback")


def time_rest(P, tua, impl, b, args):
    """Rest attention alone over the page sets: tva (run_rest_tva) vs the patched forward's unified_attention prefix."""
    L = b.L
    W = L["window"]
    mds = [b.md(P, s) for s in range(args.sets)]
    rest = mds[0].g4_pfa.rest
    out = torch.empty((b.Tpad, H, L["d"]), dtype=torch.bfloat16, device=b.q.device)
    R = rest.num_reqs
    kd = torch.ones(1, dtype=torch.float32, device=b.q.device).expand(R, L["kvh"])

    def tva(m):
        def f():
            assert P.run_rest_tva(impl, b.q, b.kc, b.vc, out, m, rest, W)
        return f

    def ua(m):
        def f():
            n = rest.num_tokens
            tua.unified_attention(
                q=b.q[:n], k=b.kc, v=b.vc, out=out[:n], cu_seqlens_q=m.query_start_loc[:R + 1],
                max_seqlen_q=rest.max_query_len, seqused_k=m.seq_lens[:R], max_seqlen_k=m.max_seq_len,
                softmax_scale=1.0, causal=True, window_size=(W - 1, 0) if W else (-1, -1),
                block_table=m.block_table[:R], softcap=0, q_descale=None, k_descale=kd, v_descale=kd,
                seq_threshold_3D=m.seq_threshold_3D,
                num_par_softmax_segments=m.num_par_softmax_segments, softmax_segm_output=m.softmax_segm_output,
                softmax_segm_max=m.softmax_segm_max, softmax_segm_expsum=m.softmax_segm_expsum)
        return f

    P.REST_TVA = True
    t_tva, mode_t = time_calls([tva(m) for m in mds])
    t_ua, mode_u = time_calls([ua(m) for m in mds])
    q3d = rest.max_query_len <= tua.MAX_3D_QUERY_LEN
    blk_q = 16 // (H // L["kvh"]) if H // L["kvh"] <= 16 else 1
    threed = q3d and R * cdiv(rest.max_query_len, max(blk_q, 1)) <= L["thr"]
    return {"rest_tva_us": round(t_tva, 2), "rest_unified_us": round(t_ua, 2), "rest_speedup": round(t_ua / t_tva, 3),
            "timing_mode": f"{mode_t}/{mode_u}", "unified_3d_expected": threed,
            "tva_cfg": {str(k): str(v) for k, v in P._REST_CFG.items() if k[0] == ("sliding" if W else "global")
                        and k[1] == R and k[2] == rest.max_query_len}}


def time_forward(impl, layer, b, P, args):
    """Eager whole patched forward (prefill kernel + rest) per layer, flag on vs off (host launch overhead included)."""
    md = b.md(P)
    out = torch.empty((b.Tpad, H, b.L["d"]), dtype=torch.bfloat16, device=b.q.device)
    res = {}
    for tag, flag in (("fwd_off_us", False), ("fwd_on_us", True)):
        P.REST_TVA = flag
        for _ in range(3):
            forward(impl, layer, b, md, out, P)
        torch.cuda.synchronize()
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(args.fwd_reps):
            forward(impl, layer, b, md, out, P)
        en.record()
        torch.cuda.synchronize()
        res[tag] = round(st.elapsed_time(en) * 1000 / args.fwd_reps, 1)
    P.REST_TVA = True
    return res


def cases(kind, rng):
    """(name, rest [(ctx, q)], prefill (ctx, q)) mixed batches like the 8K x 16 serving steps, plus edge cases."""
    def ctxs(n, lo, hi):
        return [int(lo + (hi - lo) * rng.random()) for _ in range(n)]
    out = []
    # served: 15 running requests verifying 8 drafts (q 9) / 16 at 10 drafts (q 11), one new 8K prompt chunk
    out.append(("served_14x11_fresh8k", [(c, 11) for c in ctxs(14, 7800, 9000)], (0, 7600)))
    out.append(("served_15x9_fresh8k", [(c, 9) for c in ctxs(15, 7700, 9000)], (0, 7500)))
    out.append(("mixed_q1to11_ctx1k9k", [(c, 1 + (r * 7) % 11) for r, c in enumerate(ctxs(14, 1000, 9000))],
                (2048, 6000)))
    out.append(("short_ctx_16x11", [(c, 11) for c in ctxs(16, 1000, 1600)], (0, 512)))
    out.append(("min_reqs_4", [(9000, 11), (1200, 1), (5000, 7), (3000, 11)], (4096, 4096)))
    out.append(("ctx_below_window", [(c, 11) for c in ctxs(8, 20, 900)], (0, 1000)))
    out.append(("fallback_3reqs", [(2000, 11), (8000, 9), (500, 3)], (0, 2000)))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sets", type=int, default=3, help="disjoint page sets the timing rotates over")
    p.add_argument("--fwd-reps", type=int, default=20)
    p.add_argument("--layers", default="sliding,full")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    dev = torch.device("cuda")
    P = load("g4patch_runtime_prefill_attn_g4", RT_PATH)
    assert P.REST_TVA and P.RUNTIME_MIN_Q == 16
    up, pm, tua = patched_backend(P)
    if pm is None:
        EMU["tua"] = tua
    import random
    import logging

    logging.basicConfig(level=logging.INFO)
    res = {"gpu": torch.cuda.get_device_name(), "sms": torch.cuda.get_device_properties(dev).multi_processor_count,
           "patched_forward": "emulated" if EMU else "real (exec'd patched triton_attn.py)", "rows": []}
    fails = []
    for kind in [k for k in args.layers.split(",") if k in LAYERS]:
        rng = random.Random(7 if kind == "full" else 11)
        for i, (name, rest, prefill) in enumerate(cases(kind, rng)):
            try:
                row = check_case(P, up, pm, tua, kind, name, rest, prefill, args, dev, seed=100 * i + len(kind))
            except Exception as e:  # noqa: BLE001
                import traceback

                row = {"kind": kind, "case": name, "error": repr(e)[:500], "tb": traceback.format_exc()[-1500:],
                       "ok": False}
            log({"row": row})
            res["rows"].append(row)
            if not row.get("ok"):
                fails.append(row)
        # tree step: G4_TREE_BUDGETS set without a bound tree runtime -> unified_attention (bitwise = off)
        os.environ["G4_TREE_BUDGETS"] = "25"
        try:
            rng = random.Random(3)
            row = check_case(P, up, pm, tua, kind, "fallback_tree_step", [(c, 11) for c in
                             [int(1000 + 8000 * rng.random()) for _ in range(8)]], (0, 3000), args, dev, seed=9,
                             timing=False)
        except Exception as e:  # noqa: BLE001
            row = {"kind": kind, "case": "fallback_tree_step", "error": repr(e)[:500], "ok": False}
        finally:
            os.environ.pop("G4_TREE_BUDGETS", None)
        log({"row": row})
        res["rows"].append(row)
        if not row.get("ok"):
            fails.append(row)
    # per mixed step (40 sliding + 8 full layers) on the served cases
    step = {}
    for name in ("served_14x11_fresh8k", "served_15x9_fresh8k", "mixed_q1to11_ctx1k9k", "short_ctx_16x11"):
        g = {r["kind"]: r for r in res["rows"] if r.get("case") == name and "rest_tva_us" in r}
        if len(g) == 2:
            step[name] = {k.replace("_us", "_ms"): round(sum(LAYERS[x]["count"] * g[x][k] for x in g) / 1000, 3)
                          for k in ("rest_tva_us", "rest_unified_us", "fwd_on_us", "fwd_off_us")}
    res["per_step_ms"] = step
    res["n_fail"] = len(fails)
    res["log_lines"] = sorted(str(k) for k in P._LOGGED)
    res["wall_s"] = round(time.time() - T0, 1)
    log({"summary": {"rows": len(res["rows"]), "fails": len(fails), "per_step_ms": step}})
    with open(os.path.join(os.environ.get("G4_OUT_DIR", "."), "pfa_rest_tva_check.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
