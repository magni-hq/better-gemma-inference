"""Acceptance of z-lab's DFlash drafter vs the Gemma 4 MTP draft chain, offline (HF transformers, greedy, BF16).

Prompts: the benchmark's InferenceX random dataset (``g4bench.prompts.generate``: seed 0, range ratio 0.8, chat
template, the conc-1 set of 10 prompts; first ``--n`` used), tokenized the way vLLM's /v1/completions does
(``add_special_tokens=True``). Outputs: the target's own greedy continuation (HF, KV cache, no EOS stop = ignore_eos),
cached on the Volume under /cache/dflash.

DFlash (reference: github.com/z-lab/dflash ``dflash/model.py`` @ ``REF_SHA``, ``dflash_generate``): at a verify step
whose first token x_t (the previous step's bonus token) sits at position t, the drafter gets
``noise = embed([x_t, mask x (B-1)])`` at positions t..t+B-1 and context = concat of the target's hidden states after
decoder layers [1, 10, 19, 27, 36, 45] for all committed positions 0..t-1 (``fc`` + ``hidden_norm``, shared by all 5
layers as K/V source). Sliding layers (window 2048) are causal inside the block, the full layer is bidirectional.
Block position j predicts x_{t+j} through the target's lm_head + softcap 30; greedy verification accepts the leading
matches, then the bonus token. Because the context only contains committed (= greedy) tokens, the drafter's proposal
at t is a pure function of t; ``lead[t]`` (leading matches) is computed for every t in one batched pass, and the
serving trajectory (t <- t + accepted + 1, from the first generated token) is replayed from it per verify width k.
Checked against the reference module (per-t forward) and an end-to-end no-cache DFlash loop that must reproduce the
greedy tokens.

MTP: ``g4bench.distill.train.unroll`` (serving-faithful greedy chain of google/gemma-4-12B-it-assistant, teacher-forced
along the greedy sequence), same trajectory replay at depth 4/8/12.

    g4bench modal script --path src/g4bench/dflash/accept.py --max-usd 4 --execute -- --n 8 --max-new 512
"""

from __future__ import annotations

import argparse
import json
from collections import UserDict
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from g4bench.distill.common import TARGET, out_dir, write_json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

DEV = "cuda"
BF16 = torch.bfloat16
DFLASH = ("z-lab/gemma4-12B-it-DFlash", "541d351de6dc9cd698fc348612bd5cdf03c636d0")
REF_SHA = "07ebd93db9f472af339b644bb70221ad8428328a"  # github.com/z-lab/dflash main @ 2026-11-21
CACHE = Path(os.environ.get("G4_DFLASH_ROOT", "/cache/dflash"))
SOFTCAP = 30.0


# ----------------------------------------------------------------------------------------------------------- data
def bench_prompts(tpath: str, isl: int, n: int) -> tuple[list[list[int]], dict]:
    from transformers import AutoTokenizer

    from g4bench import prompts

    ref = json.loads((Path(__file__).resolve().parents[3] / "configs" / "fingerprints-rr0.8.json").read_text())
    want = ref["points"][f"{isl}x1-s0"]["sha256"]
    for workers in (1, 8, 4, 2, 16):  # the parallel sampler seeds per chunk, so the set depends on the worker count
        reqs = prompts.generate(tpath, isl=isl, osl=1024, num_prompts=10, seed=0, range_ratio=0.8,
                                use_chat_template=True, num_workers=workers)
        fp = prompts.fingerprint(reqs)["sha256"]
        if fp == want:
            break
    tok = AutoTokenizer.from_pretrained(tpath)
    ids = [tok(r[0])["input_ids"] for r in reqs[:n]]  # vLLM /v1/completions: add_special_tokens=True
    meta = {"fingerprint_ok": fp == want, "workers": workers, "prompt_lens": [len(x) for x in ids],
            "double_bos": all(x[0] == x[1] == tok.bos_token_id for x in ids)}
    return ids, meta


@torch.no_grad()
def greedy(lm, head, ids: list[int], max_new: int) -> list[int]:
    x = torch.tensor([ids], device=DEV)
    out = lm(input_ids=x, use_cache=True)
    pkv, res = out.past_key_values, []
    for _ in range(max_new):
        nxt = (out.last_hidden_state[:, -1] @ head.t()).argmax(-1)  # softcap is monotonic
        res.append(int(nxt))
        out = lm(input_ids=nxt[:, None], past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
    return res


def greedy_cached(lm, head, prompts_ids, isl, max_new):
    p = CACHE / f"greedy_isl{isl}_n{len(prompts_ids)}_m{max_new}.json"
    if p.is_file():
        d = json.loads(p.read_text())
        if d["prompts"] == prompts_ids:
            return d["outputs"], True
    t0 = time.time()
    outs = [greedy(lm, head, x, max_new) for x in prompts_ids]
    write_json(p, {"prompts": prompts_ids, "outputs": outs, "s": time.time() - t0})
    return outs, False


# ------------------------------------------------------------------------------------------------------- target
class Capture:
    """Forward hooks on the target's decoder layers: output of layer l == HF hidden_states[l + 1]."""

    def __init__(self, lm, layer_ids):
        self.ids, self.buf, self.h = list(layer_ids), {}, []
        for l in self.ids:
            self.h.append(lm.layers[l].register_forward_hook(self._mk(l)))

    def _mk(self, l):
        def fn(_m, _i, o):
            self.buf[l] = (o[0] if isinstance(o, tuple) else o).detach()
        return fn

    def features(self):
        return torch.cat([self.buf[l] for l in self.ids], dim=-1)  # (B, S, 6*3840)


@torch.no_grad()
def target_full(lm, head, cap, ids_t):
    """Teacher-forced forward over prompt+output: context features and the target's argmax at every position."""
    out = lm(input_ids=ids_t, shared_kv_states=UserDict(), use_cache=False)
    H = out.last_hidden_state[0]
    am = torch.empty(H.shape[0], dtype=torch.long, device=DEV)
    for s in range(0, H.shape[0], 2048):
        am[s:s + 2048] = (H[s:s + 2048] @ head.t()).argmax(-1)
    return cap.features()[0], am


# -------------------------------------------------------------------------------------------------------- dflash
def load_dflash():
    try:
        import dflash  # noqa: F401
    except ImportError:  # pinned reference code only, no dependencies (they would shadow the image's numpy etc.)
        tgt = "/tmp/g4_dflash"
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", tgt,
                        f"https://github.com/z-lab/dflash/archive/{REF_SHA}.tar.gz"], check=True)
        sys.path.insert(0, tgt)
    from dflash.model import DFlashDraftModel
    from huggingface_hub import snapshot_download

    p = snapshot_download(DFLASH[0], revision=DFLASH[1])
    d = DFlashDraftModel.from_pretrained(p, attn_implementation="sdpa", dtype=BF16).to(DEV).eval()
    assert list(d.target_layer_ids) == [1, 10, 19, 27, 36, 45] and d.block_size == 16
    return d


def rope(x, cos, sin):  # x (..., S, D); cos/sin broadcastable (..., S, D)
    from transformers.models.qwen3.modeling_qwen3 import rotate_half
    return x * cos + rotate_half(x) * sin


@torch.no_grad()
def dflash_ctx_kv(d, feats):
    """Per-layer context K/V for every committed position (identical for every block that sees that position)."""
    S = feats.shape[0]
    hc = d.hidden_norm(d.fc(feats[None]))  # (1, S, 3840)
    pos = torch.arange(S, device=DEV)[None]
    cos, sin = d.rotary_emb(hc, pos)
    kv = []
    for layer in d.layers:
        a = layer.self_attn
        k = a.k_norm(a.k_proj(hc).view(1, S, -1, a.head_dim)).transpose(1, 2)
        v = a.v_proj(hc).view(1, S, -1, a.head_dim).transpose(1, 2)
        kv.append((rope(k, cos[:, None], sin[:, None]), v))
    return kv


@torch.no_grad()
def dflash_block(d, ctx_kv, emb_fn, tokens, starts, B, head):
    """Batched drafter pass: one block of size B per start t (first token tokens[t], then B-1 masks).
    Returns draft argmax (n, B-1) for positions t+1..t+B-1."""
    n = len(starts)
    st = torch.tensor(starts, device=DEV)
    smax = int(st.max())
    blk = torch.full((n, B), int(d.mask_token_id), dtype=torch.long, device=DEV)
    blk[:, 0] = tokens[st]
    h = emb_fn(blk)
    pos = st[:, None] + torch.arange(B, device=DEV)[None]
    cos, sin = d.rotary_emb(h, pos)
    cos, sin = cos[:, None], sin[:, None]
    j = torch.arange(smax, device=DEV)[None, None, :]
    qa = pos[:, :, None]
    ctx_vis = j < st[:, None, None]
    ar = torch.arange(B, device=DEV)
    for li, layer in enumerate(d.layers):
        a = layer.self_attn
        res = h
        hn = layer.input_layernorm(h)
        q = rope(a.q_norm(a.q_proj(hn).view(n, B, -1, a.head_dim)).transpose(1, 2), cos, sin)
        kb = rope(a.k_norm(a.k_proj(hn).view(n, B, -1, a.head_dim)).transpose(1, 2), cos, sin)
        vb = a.v_proj(hn).view(n, B, -1, a.head_dim).transpose(1, 2)
        kc, vc = ctx_kv[li]
        K = torch.cat([kc[:, :, :smax].expand(n, -1, -1, -1), kb], 2)
        V = torch.cat([vc[:, :, :smax].expand(n, -1, -1, -1), vb], 2)
        if a.sliding_window is not None:
            cm = ctx_vis & (qa - j < a.sliding_window)
        else:
            cm = ctx_vis.expand(n, B, smax)
        bm = (ar[None, :] <= ar[:, None]) if a.is_causal else torch.ones(B, B, dtype=torch.bool, device=DEV)
        mask = torch.cat([cm, bm[None].expand(n, B, B)], -1)[:, None]
        o = F.scaled_dot_product_attention(q, K, V, attn_mask=mask, scale=a.scaling, enable_gqa=True)
        h = res + a.o_proj(o.transpose(1, 2).reshape(n, B, -1))
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    hid = d.norm(h)[:, 1:]
    z = hid @ head.t()
    z = torch.tanh(z / SOFTCAP) * SOFTCAP  # reference compute_logits (bf16)
    return z.argmax(-1)


def leads_dflash(d, ctx_kv, emb_fn, tokens, plen, B, head, chunk=64):
    L = tokens.shape[0]
    starts = list(range(plen, L - 15))
    out = []
    for c in range(0, len(starts), chunk):
        s = starts[c:c + chunk]
        am = dflash_block(d, ctx_kv, emb_fn, tokens, s, B, head)
        st = torch.tensor(s, device=DEV)
        lab = tokens[st[:, None] + torch.arange(1, B, device=DEV)[None]]
        out += torch.cumprod((am == lab).int(), -1).sum(-1).tolist()
    return out  # index t - plen


@torch.no_grad()
def ref_check(d, feats, emb_fn, tokens, plen, head, mine_fn, ts):
    """Reference module forward (no cache, full context) vs the batched path at a few block starts."""
    res = []
    for t in ts:
        blk = torch.full((1, 16), int(d.mask_token_id), dtype=torch.long, device=DEV)
        blk[0, 0] = tokens[t]
        hid = d(target_hidden=feats[None, :t], noise_embedding=emb_fn(blk),
                position_ids=torch.arange(t + 16, device=DEV)[None], past_key_values=None, use_cache=False)[:, 1:]
        ref = d.compute_logits(hid, lambda x: x @ head.t()).argmax(-1)[0]
        mine = mine_fn([t])[0]
        res.append({"t": t, "argmax_equal_frac": round(float((ref == mine).float().mean()), 4)})
    return res


@torch.no_grad()
def e2e_loop(lm, head, cap, d, emb_fn, prompt, ref_out, n_new):
    """The DFlash loop itself, target verified by full no-cache forwards: tokens must equal the greedy reference."""
    seq = list(prompt)
    x = torch.tensor([seq], device=DEV)
    feats, am = target_full(lm, head, cap, x)
    seq.append(int(am[-1]))
    accs = []
    while len(seq) - len(prompt) < n_new:
        t = len(seq) - 1
        blk = torch.full((1, 16), int(d.mask_token_id), dtype=torch.long, device=DEV)
        blk[0, 0] = seq[t]
        hid = d(target_hidden=feats[None, :t], noise_embedding=emb_fn(blk),
                position_ids=torch.arange(t + 16, device=DEV)[None], past_key_values=None, use_cache=False)[:, 1:]
        blk[0, 1:] = d.compute_logits(hid, lambda z: z @ head.t()).argmax(-1)[0]
        f2, am2 = target_full(lm, head, cap, torch.tensor([seq[:t] + blk[0].tolist()], device=DEV))
        post = am2[t:t + 16]
        acc = int(torch.cumprod((blk[0, 1:] == post[:-1]).int(), 0).sum())
        seq += blk[0, 1:acc + 1].tolist() + [int(post[acc])]
        feats = f2
        accs.append(acc + 1)
    gen = seq[len(prompt):len(prompt) + n_new]
    return {"n_new": n_new, "tokens_equal_greedy": gen == ref_out[:n_new],
            "first_mismatch": next((i for i, (a, b) in enumerate(zip(gen, ref_out)) if a != b), None),
            "accept_lengths": accs}


# --------------------------------------------------------------------------------------------------------- replay
def trajectory(lead: list[int], cap_k: int, n_pos: int) -> list[int]:
    """Tokens per verify step (accepted drafts + bonus) along the serving trajectory from the first generated token."""
    t, out = 0, []
    while t < n_pos:
        a = min(lead[t], cap_k)
        out.append(a + 1)
        t += a + 1
    return out


def summ(steps: list[int], kmax: int) -> dict:
    a = np.array(steps)
    return {"steps": len(a), "tokens_per_step": round(float(a.mean()), 3), "p50": float(np.median(a)),
            "p10": float(np.percentile(a, 10)), "p90": float(np.percentile(a, 90)),
            "frac_full": round(float((a == kmax + 1).mean()), 3),
            "hist": np.bincount(a, minlength=kmax + 2)[1:].tolist()}


# ----------------------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--isl", default="1024,8192")
    ap.add_argument("--e2e-new", type=int, default=128)
    ap.add_argument("--no-mtp", action="store_true")
    a = ap.parse_args()

    from huggingface_hub import snapshot_download

    from g4bench.distill import train as T

    t_all = time.time()
    tpath = snapshot_download(TARGET[0], revision=TARGET[1])
    isls = [int(x) for x in a.isl.split(",")]
    bench = {isl: bench_prompts(tpath, isl, a.n) for isl in isls}  # before CUDA init (the sampler may fork)
    lm, head = T.load_target()
    d = load_dflash()
    cap = Capture(lm, d.target_layer_ids)
    W = lm.embed_tokens.weight
    emb = {"raw": lambda b: F.embedding(b, W),  # reference torch path (_raw_input_embeddings, scale 1.0)
           "scaled": lambda b: lm.embed_tokens(b)}  # x embed_scale (bf16 sqrt(3840)), the MLX path's semantics
    mtp = None if a.no_mtp else T.load_draft()
    res = {"target": TARGET, "dflash": DFLASH, "dflash_ref": f"github.com/z-lab/dflash@{REF_SHA}",
           "mtp": None if a.no_mtp else T.DRAFT, "args": vars(a), "isl": {}}
    for isl in isls:
        P, pmeta = bench[isl]
        outs, cached = greedy_cached(lm, head, P, isl, a.max_new)
        r = {"prompts": pmeta, "greedy_cached": cached, "argmax_agree": [], "lead": {}, "checks": {}}
        leads = {k: [] for k in ("b16_raw", "b16_scaled", "b5", "b9", "b13", "mtp")}
        for i, (p, o) in enumerate(zip(P, outs)):
            toks = torch.tensor(p + o, device=DEV)
            plen, L = len(p), len(p) + len(o)
            feats, am = target_full(lm, head, cap, toks[None])
            r["argmax_agree"].append(round(float((am[plen - 1:L - 1] == toks[plen:]).float().mean()), 4))
            r.setdefault("argmax_mismatch_idx", []).append(
                (am[plen - 1:L - 1] != toks[plen:]).nonzero()[:, 0].tolist()[:12])  # near ties (BF16 cache vs full)
            kv = dflash_ctx_kv(d, feats)
            for e in ("raw", "scaled"):
                leads[f"b16_{e}"].append(leads_dflash(d, kv, emb[e], toks, plen, 16, head))
            if i == 0:
                best = max(("raw", "scaled"), key=lambda e: sum(leads[f"b16_{e}"][0]))
                r["checks"]["ref_module"] = ref_check(
                    d, feats, emb[best], toks, plen, head,
                    lambda s: dflash_block(d, kv, emb[best], toks, s, 16, head), [plen, plen + 7, L - 40])
            for B in (5, 9, 13):
                leads[f"b{B}"].append(leads_dflash(d, kv, emb[best], toks, plen, B, head))
            del feats, kv
            if mtp is not None:
                ids, lens, plens = toks[None], torch.tensor([L], device=DEV), torch.tensor([plen], device=DEV)
                _, _, m, v = T.unroll(mtp[0], mtp[1], lm, head, ids, lens, plens, 12, train=False)
                lead = torch.cumprod(m[0].int(), -1).sum(-1).tolist()  # query q <-> t = plen + q
                leads["mtp"].append(lead)
            if i == 0 and isl == 1024 and a.e2e_new:
                r["checks"]["e2e"] = e2e_loop(lm, head, cap, d, emb[best], p, o, a.e2e_new)
                e = r["checks"]["e2e"]
                fm = e["first_mismatch"] if e["first_mismatch"] is not None else a.e2e_new
                e["first_mismatch_is_full_forward_near_tie"] = fm in r["argmax_mismatch_idx"][0]
                loop = []  # loop steps that end before the first divergence from the cached greedy reference
                for x in e["accept_lengths"]:
                    if sum(loop) + x > fm:
                        break
                    loop.append(x)
                sim = trajectory(leads[f"b16_{best}"][0], 15, sum(loop))
                e["steps_compared"] = len(loop)
                e["sim_matches_loop"] = sim[:len(loop)] == loop
            torch.cuda.empty_cache()
        r["embedding"] = best
        n_pos = [len(x) for x in leads["b16_raw"]]  # common replay horizon: t <= L-16
        cfgs = {f"dflash_b16_k{k}": ("b16_" + best, k) for k in (4, 8, 12, 15)}
        cfgs |= {f"dflash_b16_other_emb_k15": ("b16_" + ("scaled" if best == "raw" else "raw"), 15)}
        cfgs |= {f"dflash_native_b{k + 1}": (f"b{k + 1}", k) for k in (4, 8, 12)}
        if mtp is not None:
            cfgs |= {f"mtp_d{k}": ("mtp", k) for k in (4, 8, 12)}
        for name, (key, k) in cfgs.items():
            steps = sum((trajectory(lead, k, n) for lead, n in zip(leads[key], n_pos)), [])
            allpos = [min(x, k) + 1 for lead, n in zip(leads[key], n_pos) for x in lead[:n]]
            r["lead"][name] = {"trajectory": summ(steps, k), "position_avg_tokens": round(float(np.mean(allpos)), 3),
                               "per_prompt": [round(float(np.mean(trajectory(lead, k, n))), 2)
                                              for lead, n in zip(leads[key], n_pos)]}
        res["isl"][isl] = r
        print(json.dumps({isl: {n: v["trajectory"]["tokens_per_step"] for n, v in r["lead"].items()}}), flush=True)
    res["wall_s"] = round(time.time() - t_all, 1)
    write_json(out_dir() / "accept.json", res)
    print(json.dumps(res, indent=1)[:5000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
