"""Train / evaluate / export the Gemma 4 12B MTP draft on the target's own greedy outputs (self-distillation).

What serving does (vLLM 0.33.0 ``gemma4_mtp.py`` + ``v1/worker/gpu/spec_decode/gemma4/speculator.py``), and what this
script reproduces in training:

* target hidden ``h_i`` = the target model's returned hidden state = last decoder layer output AFTER the final RMSNorm
  (the one its lm_head reads; ``Gemma4Model.forward`` -> ``self.norm``; MTP gets no aux hidden states);
* draft pass 1 at position ``i``: input ``pre_projection([embed(x_{i+1}) * sqrt(3840), h_i])`` (target embedding table,
  bf16 normalizer), RoPE position ``i``, queries attend the TARGET's K/V of positions ``0..i`` (each draft layer reads the
  last non-shared target layer of its type: layer 46 sliding (window 1024) / layer 47 full), predicts ``x_{i+2}``;
* pass k > 1: input token = previous draft token, input hidden = previous pass's ``post_projection(norm(h))``; positions
  and seq_len stay constant (``advance_draft_positions`` False), so the query keeps position ``i`` and K/V ``0..i``;
* logits = draft lm_head (draft-dim 262144 x 1024, tied to the draft's own embed_tokens; no softcap, no centroids for
  this checkpoint). Kept frozen here (it is also what the INT4 head-scan patch quantizes).

Training: token inputs teacher-forced to the target's tokens (= the draft's own tokens whenever the chain is still
accepted), hidden-state recurrence unrolled ``--steps`` passes with BPTT; loss per pass = (1 - a) CE(target greedy
token) + a KL(target softmax || draft softmax), pass k weighted ``decay^(k-1)``. Only response positions are queried.

Eval (held-out split): pass-1 top-1 agreement, per-depth teacher-forced agreement, and the greedy chain's accepted
length at depth 12 (``common.leading_matches``), before vs after.

    g4bench modal script --path src/g4bench/distill/train.py --max-usd 8 --execute -- eval --data uc1 --tag base
    g4bench modal script --path src/g4bench/distill/train.py --max-usd 8 --execute -- train --data uc1 --run r1
    g4bench modal script --path src/g4bench/distill/train.py --max-usd 8 --execute -- export --run r1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from collections import UserDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from g4bench.distill.common import (  # noqa: E402
    DISTILL_ROOT, DRAFT, SLIDING_WINDOW, TARGET, chain_summary, leading_matches, load_split, out_dir, write_json,
)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

DEV = "cuda"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
BF16 = torch.bfloat16
TARGET_SOFTCAP = 30.0  # target text_config.final_logit_softcapping


# --------------------------------------------------------------------------------------------------------- models
def load_target():
    from huggingface_hub import snapshot_download
    from transformers import Gemma4UnifiedForConditionalGeneration

    p = snapshot_download(TARGET[0], revision=TARGET[1])
    m = Gemma4UnifiedForConditionalGeneration.from_pretrained(p, dtype=BF16, attn_implementation="sdpa").to(DEV)
    m.eval().requires_grad_(False)
    lm = m.model.language_model
    assert lm.layers[46].self_attn.store_full_length_kv and lm.layers[47].self_attn.store_full_length_kv
    return lm, m.lm_head.weight  # tied to the (unscaled) embedding table


def load_draft(path: str | None = None):
    from huggingface_hub import snapshot_download
    from transformers import Gemma4UnifiedAssistantForCausalLM

    p = path or snapshot_download(DRAFT[0], revision=DRAFT[1])
    d = Gemma4UnifiedAssistantForCausalLM.from_pretrained(p, dtype=torch.float32, attn_implementation="sdpa").to(DEV)
    assert all(l.self_attn.is_kv_shared_layer for l in d.model.layers)
    head = d.lm_head.weight.detach().to(BF16).contiguous()  # frozen draft-dim head
    for n, q in d.named_parameters():
        q.requires_grad_(not (n.startswith("lm_head") or n.startswith("model.embed_tokens")))
    return d, head


def trainable(d):
    return {n: q for n, q in d.named_parameters() if q.requires_grad}


# ---------------------------------------------------------------------------------------------------------- batches
def make_batches(seqs, tok_budget: int, shuffle: bool, seed: int = 0):
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]["ids"]))
    batches, cur, mx = [], [], 0
    for i in order:
        L = len(seqs[i]["ids"])
        if cur and max(mx, L) * (len(cur) + 1) > tok_budget:
            batches.append(cur)
            cur, mx = [], 0
        cur.append(i)
        mx = max(mx, L)
    if cur:
        batches.append(cur)
    if shuffle:
        random.Random(seed).shuffle(batches)
    return batches


def collate(seqs, idx):
    rows = [seqs[i] for i in idx]
    L = max(len(r["ids"]) for r in rows)
    ids = torch.zeros(len(rows), L, dtype=torch.long)
    lens = torch.tensor([len(r["ids"]) for r in rows])
    plens = torch.tensor([r["plen"] for r in rows])
    for b, r in enumerate(rows):
        ids[b, :len(r["ids"])] = torch.from_numpy(r["ids"].astype("int64"))
    kinds = torch.tensor([r["kind"] for r in rows])
    return ids.to(DEV), lens.to(DEV), plens.to(DEV), kinds.to(DEV)


@torch.no_grad()
def target_forward(lm, ids):
    kv = UserDict()
    out = lm(input_ids=ids, shared_kv_states=kv, use_cache=False)
    emb = lm.embed_tokens(ids)  # weight * bf16(sqrt(3840)) = vLLM's embed_input_ids
    return out.last_hidden_state, emb, {"full_attention": kv["full_attention"], "sliding_attention": kv["sliding_attention"]}


def query_layout(lens, plens):
    """Query positions i = plen-1 .. len-2 per row (x_{i+1} is a response token), padded to Qmax."""
    q = lens - plens  # >= 1 when the response is non-empty
    Q = int(q.max())
    ar = torch.arange(Q, device=DEV)
    qpos = (plens - 1)[:, None] + ar[None, :]
    qvalid = ar[None, :] < q[:, None]
    qpos = torch.where(qvalid, qpos, (plens - 1)[:, None])
    return qpos, qvalid


def draft_masks(qpos, S):
    j = torch.arange(S, device=DEV)[None, None, :]
    i = qpos[:, :, None]
    full = j <= i
    swa = full & (j > i - SLIDING_WINDOW)
    return {"full_attention": full[:, None], "sliding_attention": swa[:, None]}


def draft_pass(d, emb_in, hid_in, qpos, masks, kv):
    """One serving draft pass over all query rows. Returns (normed draft hidden [for logits], backbone hidden [fed back])."""
    x = d.pre_projection(torch.cat([emb_in, hid_in], dim=-1))
    o = d.model(inputs_embeds=x, position_ids=qpos, attention_mask=masks, shared_kv_states=UserDict(kv), use_cache=False)
    hn = o.last_hidden_state
    return hn, d.post_projection(hn)


def gather_rows(t, b_idx, pos):
    return t[b_idx, pos]


# ------------------------------------------------------------------------------------------------------------ loss
def _chunk_loss(h, head, labels, tl_all, tidx, kl_w):
    z = (h.to(BF16) @ head.t()).float()
    tlogp = None if tl_all is None else tl_all[tidx]
    lse = torch.logsumexp(z, dim=-1)
    ce = lse - z.gather(1, labels[:, None]).squeeze(1)
    if tlogp is None or kl_w == 0:
        return ce, ce.detach() * 0, z.argmax(-1)
    logq = z - lse[:, None]
    tl = tlogp.float()
    kl = (tl.exp() * (tl - logq)).sum(-1)
    return (1 - kl_w) * ce + kl_w * kl, kl.detach(), z.argmax(-1)


def chunked_loss(h, head, labels, tl_all, tidx, kl_w, chunk=1024):
    from torch.utils.checkpoint import checkpoint

    losses, kls, am = [], [], []
    for s in range(0, h.shape[0], chunk):
        sl = slice(s, s + chunk)
        lo, kl, a = checkpoint(_chunk_loss, h[sl], head, labels[sl], tl_all, None if tidx is None else tidx[sl],
                               kl_w, use_reentrant=False)
        losses.append(lo)
        kls.append(kl)
        am.append(a)
    return torch.cat(losses), torch.cat(kls), torch.cat(am)


@torch.no_grad()
def teacher_logp(H, b_idx, pos, tgt_head, chunk=2048):
    out = torch.empty(len(b_idx), tgt_head.shape[0], dtype=BF16, device=DEV)
    for s in range(0, len(b_idx), chunk):
        z = (H[b_idx[s:s + chunk], pos[s:s + chunk]] @ tgt_head.t()).float()
        z = TARGET_SOFTCAP * torch.tanh(z / TARGET_SOFTCAP)
        out[s:s + chunk] = torch.log_softmax(z, -1).to(BF16)
    return out


# ------------------------------------------------------------------------------------------------------- unrolled
def unroll(d, head, lm, tgt_head, ids, lens, plens, steps, *, train: bool, kl_w: float = 0.0, decay: float = 0.8):
    """Runs ``steps`` serving draft passes for all response positions of a batch.

    Returns (weighted loss or None, per-step stats, match tensor (B, Q, steps) bool, valid (B, Q, steps) bool)."""
    H, E, kv = target_forward(lm, ids)
    B, S = ids.shape
    qpos, qvalid = query_layout(lens, plens)
    masks = draft_masks(qpos, S)
    bidx = torch.arange(B, device=DEV)[:, None].expand_as(qpos)
    last = (lens - 1)[:, None]
    hid = H[bidx, qpos]  # h_i
    tl_all = None
    if train and kl_w > 0:
        # teacher log-probs for every target position t in [plen, len-2] (label x_{t+1}); indexed per (row, t)
        tq = torch.clamp(qpos + 1, max=S - 1)
        tvalid = qvalid & (qpos + 1 <= last - 1)
        tb, tt = bidx[tvalid], tq[tvalid]
        lut = torch.full((B, S), -1, dtype=torch.long, device=DEV)
        lut[tb, tt] = torch.arange(len(tb), device=DEV)
        tl_all = teacher_logp(H, tb, tt, tgt_head)
    total, wsum = 0.0, 0.0
    stats, matches, valids = [], [], []
    for k in range(1, steps + 1):
        pin = torch.clamp(qpos + k, max=S - 1)
        plab = torch.clamp(qpos + k + 1, max=S - 1)
        valid = qvalid & (qpos + k + 1 <= last)
        with torch.autocast("cuda", dtype=BF16, enabled=True):
            if train:  # recompute each pass in backward: activations of `steps` passes would not fit
                from torch.utils.checkpoint import checkpoint
                hn, hid_next = checkpoint(draft_pass, d, E[bidx, pin], hid, qpos, masks, kv, use_reentrant=False)
            else:
                hn, hid_next = draft_pass(d, E[bidx, pin], hid, qpos, masks, kv)
        sel = valid
        labels = ids[bidx, plab][sel]
        hrows = hn[sel]
        if train:
            tidx = None if tl_all is None else lut[bidx[sel], pin[sel]]
            lo, kl, am = chunked_loss(hrows, head, labels, tl_all, tidx, kl_w)
            w = decay ** (k - 1)
            total = total + w * lo.sum()
            wsum += w * lo.numel()
            stats.append({"k": k, "n": int(lo.numel()), "loss": float(lo.detach().mean()),
                          "kl": float(kl.mean()) if kl_w > 0 else None, "acc": float((am == labels).float().mean())})
        else:
            am = torch.empty_like(labels)
            for s in range(0, hrows.shape[0], 4096):
                am[s:s + 4096] = (hrows[s:s + 4096].to(BF16) @ head.t()).argmax(-1)
        m = torch.zeros_like(valid)
        m[sel] = am == labels
        matches.append(m)
        valids.append(valid)
        hid = hid_next
    loss = total / max(wsum, 1.0) if train else None
    return loss, stats, torch.stack(matches, -1), torch.stack(valids, -1)


# ------------------------------------------------------------------------------------------------------------ eval
@torch.no_grad()
def evaluate(d, head, lm, tgt_head, seqs, depth=12, tok_budget=8192, max_seqs=None, kinds=("all", "chat", "raw")):
    d.eval()
    seqs = seqs[:max_seqs] if max_seqs else seqs
    agg = {k: {"lead": [], "hit": [0] * depth, "cnt": [0] * depth} for k in kinds}
    for bi in make_batches(seqs, tok_budget, shuffle=False):
        ids, lens, plens, kd = collate(seqs, bi)
        _, _, m, v = unroll(d, head, lm, tgt_head, ids, lens, plens, depth, train=False)
        full = v.all(-1)  # positions with all `depth` labels inside the sequence
        lead = torch.cumprod(m.int(), -1).sum(-1)
        for name in kinds:
            rowmask = torch.ones_like(kd, dtype=torch.bool) if name == "all" else (kd == (1 if name == "raw" else 0))
            rm = rowmask[:, None]
            agg[name]["lead"] += lead[full & rm].tolist()
            for k in range(depth):
                vk = v[..., k] & rm
                agg[name]["hit"][k] += int((m[..., k] & vk).sum())
                agg[name]["cnt"][k] += int(vk.sum())
    out = {}
    for name, a in agg.items():
        if not a["lead"]:
            continue
        out[name] = {"top1_pass1": round(a["hit"][0] / max(a["cnt"][0], 1), 4),
                     "teacher_forced_acc_by_depth": [round(h / max(c, 1), 4) for h, c in zip(a["hit"], a["cnt"])],
                     "chain": chain_summary(a["lead"], depth),
                     "chain_d4": chain_summary(a["lead"], 4), "chain_d8": chain_summary(a["lead"], 8)}
    d.train()
    return out


@torch.no_grad()
def check_wiring(d, lm, seqs, n_pos=6):
    """Batched training path vs the official HF assistant forward (q_len 1, K/V sliced to 0..i) at a few positions,
    plus the HF target's argmax vs the vLLM-generated greedy tokens."""
    s = seqs[0]
    ids, lens, plens, _ = collate(seqs, [0])
    H, E, kv = target_forward(lm, ids)
    qpos, _ = query_layout(lens, plens)
    masks = draft_masks(qpos, ids.shape[1])
    bidx = torch.zeros_like(qpos)
    with torch.autocast("cuda", dtype=BF16):
        hn, _ = draft_pass(d, E[bidx, torch.clamp(qpos + 1, max=ids.shape[1] - 1)], H[bidx, qpos], qpos, masks, kv)
    res = []
    Q = qpos.shape[1]
    for q in sorted({0, 1, Q // 3, Q // 2, Q - 3, Q - 2})[:n_pos]:
        if q < 0 or q >= Q - 1:
            continue
        i = int(qpos[0, q])
        x = torch.cat([E[:, i + 1:i + 2], H[:, i:i + 1]], -1)
        sk = {"full_attention": tuple(t[:, :, :i + 1] for t in kv["full_attention"]),
              "sliding_attention": tuple(t[:, :, max(0, i + 1 - SLIDING_WINDOW):i + 1] for t in kv["sliding_attention"])}
        with torch.autocast("cuda", dtype=BF16):
            ref = d(inputs_embeds=x, position_ids=torch.tensor([[i]], device=DEV), shared_kv_states=sk).logits[0, -1]
            mine = d.lm_head(hn[0, q])
        res.append({"pos": i, "argmax_equal": int(ref.argmax()) == int(mine.argmax()),
                    "max_abs_diff": round(float((ref.float() - mine.float()).abs().max()), 4)})
    tgt_logits = (H[0, plens[0] - 1:lens[0] - 1] @ lm.embed_tokens.weight.t()).argmax(-1)
    agree = float((tgt_logits == ids[0, plens[0]:lens[0]]).float().mean())
    return {"draft_vs_hf_assistant": res, "hf_target_argmax_vs_vllm_tokens": round(agree, 4), "len": len(s["ids"])}


# ------------------------------------------------------------------------------------------------------------ main
def run_dir(run):
    return DISTILL_ROOT / "runs" / run


def cmd_eval(a):
    lm, tgt_head = load_target()
    path = None
    if a.ckpt:
        path = str(DISTILL_ROOT / "ckpt" / a.ckpt)
    d, head = load_draft(path)
    ev = load_split(DISTILL_ROOT / "data" / a.data / "eval.npz")
    t0 = time.time()
    res = {"tag": a.tag, "draft": path or f"{DRAFT[0]}@{DRAFT[1]}", "data": a.data,
           "wiring": check_wiring(d, lm, ev) if a.check else None}
    res["eval"] = evaluate(d, head, lm, tgt_head, ev, depth=a.depth, max_seqs=a.max_seqs)
    res["eval_s"] = round(time.time() - t0, 1)
    write_json(out_dir() / f"eval_{a.tag}.json", res)
    print(json.dumps(res, indent=1)[:6000])


def cmd_train(a):
    t_start = time.time()
    lm, tgt_head = load_target()
    rd = run_dir(a.run)
    rd.mkdir(parents=True, exist_ok=True)
    ck = rd / "state.pt"
    d, head = load_draft()
    params = trainable(d)
    opt = torch.optim.AdamW(list(params.values()), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0, eps=1e-8)
    tr = load_split(DISTILL_ROOT / "data" / a.data / "train.npz")
    ev = load_split(DISTILL_ROOT / "data" / a.data / "eval.npz")
    if a.max_train:
        tr = tr[:a.max_train]
    per_epoch = len(make_batches(tr, a.tok_budget, shuffle=False))
    total = per_epoch * a.epochs
    state = {"step": 0, "log": []}
    if ck.exists():
        sd = torch.load(ck, map_location=DEV, weights_only=False)
        d.load_state_dict(sd["draft"], strict=False)
        opt.load_state_dict(sd["opt"])
        state = sd["state"]
        print(f"resumed at step {state['step']}/{total}", flush=True)
    cfg = vars(a) | {"total_steps": total, "per_epoch": per_epoch, "n_train": len(tr),
                     "trainable_params": sum(q.numel() for q in params.values())}
    write_json(rd / "config.json", cfg)

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        p = (s - a.warmup) / max(total - a.warmup, 1)
        return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))

    def save():
        torch.save({"draft": {n: q.detach() for n, q in params.items()}, "opt": opt.state_dict(), "state": state},
                   rd / "state.tmp")
        os.replace(rd / "state.tmp", ck)

    d.train()
    deadline = t_start + a.max_minutes * 60
    last_save = time.time()
    log_f = open(out_dir() / f"train_{a.run}.jsonl", "a", encoding="utf-8")
    stop_reason = "done"
    while state["step"] < total:
        ep, within = divmod(state["step"], per_epoch)
        batches = make_batches(tr, a.tok_budget, shuffle=True, seed=1000 + ep)
        for bi in batches[within:]:
            if time.time() > deadline:
                stop_reason = "time"
                break
            t0 = time.time()
            ids, lens, plens, _ = collate(tr, bi)
            for g in opt.param_groups:
                g["lr"] = lr_at(state["step"])
            loss, stats, _, _ = unroll(d, head, lm, tgt_head, ids, lens, plens, a.steps, train=True, kl_w=a.kl,
                                       decay=a.decay)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(list(params.values()), a.clip)
            opt.step()
            state["step"] += 1
            if state["step"] % a.log_every == 0 or state["step"] == 1:
                rec = {"step": state["step"], "epoch": ep, "lr": round(lr_at(state["step"] - 1), 8),
                       "loss": round(float(loss), 4), "gnorm": round(float(gn), 3), "s": round(time.time() - t0, 2),
                       "acc_by_k": [round(x["acc"], 4) for x in stats], "rows": sum(x["n"] for x in stats),
                       "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
                state["log"].append(rec)
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                print(rec, flush=True)
            if time.time() - last_save > a.save_every_min * 60:
                save()
                last_save = time.time()
        if stop_reason == "time":
            break
    save()
    res = {"run": a.run, "step": state["step"], "total": total, "stop": stop_reason,
           "train_minutes": round((time.time() - t_start) / 60, 1)}
    if state["step"] >= total or a.eval_on_stop:
        res["eval"] = evaluate(d, head, lm, tgt_head, ev, depth=12, max_seqs=a.eval_seqs)
        state.setdefault("evals", []).append({"step": state["step"], "eval": res["eval"]})
        save()
    if state["step"] >= total:
        res["export"] = str(export(d, a.run, cfg))
    write_json(out_dir() / f"result_{a.run}.json", res)
    print(json.dumps(res, indent=1)[:4000])


def export(d, run, cfg) -> Path:
    """BF16 checkpoint with exactly the original keys and files; only trained tensors replaced."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    src = Path(snapshot_download(DRAFT[0], revision=DRAFT[1]))
    dst = DISTILL_ROOT / "ckpt" / run
    dst.mkdir(parents=True, exist_ok=True)
    trained = {n: q.detach().to(BF16).cpu().contiguous() for n, q in d.named_parameters() if q.requires_grad}
    out, replaced = {}, []
    with safe_open(str(src / "model.safetensors"), "pt") as f:
        meta = f.metadata()
        for k in f.keys():
            t = f.get_tensor(k)
            if k in trained:
                assert trained[k].shape == t.shape and t.dtype == BF16, k
                out[k] = trained[k]
                replaced.append(k)
            else:
                out[k] = t
    missing = sorted(set(trained) - set(replaced))
    assert not missing, f"trained tensors without a checkpoint key: {missing}"
    save_file(out, str(dst / "model.safetensors"), metadata=meta or {"format": "pt"})
    for fn in os.listdir(src):
        if fn != "model.safetensors" and not fn.startswith(".") and (src / fn).is_file():
            shutil.copyfile(src / fn, dst / fn)
    write_json(dst / "distill_meta.json", {"base": DRAFT, "target": TARGET, "replaced_keys": len(replaced),
                                           "frozen_keys": sorted(set(out) - set(replaced)), "train_config": cfg})
    return dst


def cmd_export(a):
    d, _ = load_draft()
    sd = torch.load(run_dir(a.run) / "state.pt", map_location=DEV, weights_only=False)
    d.load_state_dict(sd["draft"], strict=False)
    cfg = json.loads((run_dir(a.run) / "config.json").read_text())
    p = export(d, a.ckpt or a.run, cfg)
    write_json(out_dir() / f"export_{a.run}.json", {"run": a.run, "step": sd["state"]["step"], "path": str(p)})
    print(p)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--data", required=True)
    e.add_argument("--tag", required=True)
    e.add_argument("--ckpt", help="name under <root>/ckpt (default: the pinned original draft)")
    e.add_argument("--depth", type=int, default=12)
    e.add_argument("--max-seqs", type=int)
    e.add_argument("--check", action="store_true", help="wiring check vs the HF assistant forward")
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--run", required=True)
    t.add_argument("--steps", type=int, default=8, help="unrolled draft passes")
    t.add_argument("--kl", type=float, default=0.5, help="KL weight a in (1-a) CE + a KL")
    t.add_argument("--decay", type=float, default=0.8)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--min-lr-frac", type=float, default=0.1)
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--clip", type=float, default=1.0)
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--tok-budget", type=int, default=8192)
    t.add_argument("--max-train", type=int)
    t.add_argument("--max-minutes", type=float, default=95)
    t.add_argument("--save-every-min", type=float, default=15)
    t.add_argument("--log-every", type=int, default=20)
    t.add_argument("--eval-seqs", type=int, default=1000)
    t.add_argument("--eval-on-stop", action="store_true")
    x = sub.add_parser("export")
    x.add_argument("--run", required=True)
    x.add_argument("--ckpt")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    {"eval": cmd_eval, "train": cmd_train, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()
