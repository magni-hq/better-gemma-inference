"""Cost of one DFlash drafter pass (block 16) on the GPU, BF16, by batch size and context length.

Serving-shaped step per request: ``--new`` freshly committed context tokens (fc + hidden_norm, then K/V for all 5
layers written into a preallocated drafter KV cache of ``ctx`` tokens) and one 16-token block through the 5 layers
(sliding layers read the last 2047 context K/V + causal block, the full layer reads all context + the whole block).
Timed eager and as a captured CUDA graph, excluding the LM head; the LM head (target's 262144 x 3840, shared with the
target) over 15 positions x batch plus argmax is timed separately. Weights: z-lab/gemma4-12B-it-DFlash (random
activations; cost does not depend on values).

    g4bench modal script --path src/g4bench/dflash/bench.py --max-usd 1 --execute
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from g4bench.distill.common import TARGET, out_dir, write_json  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from g4bench.dflash.accept import BF16, DEV, load_dflash, rope  # noqa: E402

BLOCK = 16


def make_step(d, B, ctx, new):
    cfg = d.config
    hd, nkv = cfg.head_dim, cfg.num_key_value_heads
    th = torch.randn(B, new, len(d.target_layer_ids) * cfg.hidden_size, device=DEV, dtype=BF16)
    noise = torch.randn(B, BLOCK, cfg.hidden_size, device=DEV, dtype=BF16)
    S = ctx + new
    K = [torch.randn(B, nkv, S, hd, device=DEV, dtype=BF16) for _ in d.layers]
    V = [torch.randn(B, nkv, S, hd, device=DEV, dtype=BF16) for _ in d.layers]
    pos_c = torch.arange(ctx, S, device=DEV)[None].expand(B, -1)
    pos_b = torch.arange(S, S + BLOCK, device=DEV)[None].expand(B, -1)
    win = cfg.sliding_window - 1
    nc = min(win, S)
    # sliding mask over [last nc context keys, block]: context window by absolute position, causal inside the block
    qa = (S + torch.arange(BLOCK, device=DEV))[:, None]
    kpos = torch.cat([torch.arange(S - nc, S, device=DEV), S + torch.arange(BLOCK, device=DEV)])[None]
    smask = ((kpos < S) & (qa - kpos < cfg.sliding_window)) | ((kpos >= S) & (kpos <= qa))
    smask = smask[None, None]

    def step():
        hc = d.hidden_norm(d.fc(th))
        cc, sc = d.rotary_emb(hc, pos_c)
        cb, sb = d.rotary_emb(noise, pos_b)
        cc, sc, cb, sb = cc[:, None], sc[:, None], cb[:, None], sb[:, None]
        h = noise
        for li, layer in enumerate(d.layers):
            a = layer.self_attn
            K[li][:, :, ctx:] = rope(a.k_norm(a.k_proj(hc).view(B, new, nkv, hd)).transpose(1, 2), cc, sc)
            V[li][:, :, ctx:] = a.v_proj(hc).view(B, new, nkv, hd).transpose(1, 2)
            res = h
            hn = layer.input_layernorm(h)
            q = rope(a.q_norm(a.q_proj(hn).view(B, BLOCK, -1, hd)).transpose(1, 2), cb, sb)
            kb = rope(a.k_norm(a.k_proj(hn).view(B, BLOCK, nkv, hd)).transpose(1, 2), cb, sb)
            vb = a.v_proj(hn).view(B, BLOCK, nkv, hd).transpose(1, 2)
            if a.sliding_window is not None:
                Kx, Vx, m = K[li][:, :, S - nc:], V[li][:, :, S - nc:], smask
            else:
                Kx, Vx, m = K[li], V[li], None
            o = F.scaled_dot_product_attention(q, torch.cat([Kx, kb], 2), torch.cat([Vx, vb], 2), attn_mask=m,
                                               scale=a.scaling, enable_gqa=True)
            h = res + a.o_proj(o.transpose(1, 2).reshape(B, BLOCK, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return d.norm(h)[:, 1:]

    return step


def timeit(fn, iters=40, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for s, e in ev:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    t = sorted(s.elapsed_time(e) for s, e in ev)
    return round(t[len(t) // 2], 4)


def graphed(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g.replay


@torch.inference_mode()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="1,4,16,64")
    ap.add_argument("--ctx", default="1024,8192")
    ap.add_argument("--new", type=int, default=7, help="newly committed tokens per request per step (~acceptance)")
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    d = load_dflash()
    p = snapshot_download(TARGET[0], revision=TARGET[1])
    with safe_open(str(Path(p) / "model.safetensors"), "pt", device=DEV) as f:
        key = next(k for k in f.keys() if k.endswith("language_model.embed_tokens.weight"))
        W = f.get_tensor(key).to(BF16)  # target lm_head (tied)
    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "new_ctx_tokens": a.new, "draft": [],
           "lm_head": [], "draft_params_M": round(sum(x.numel() for x in d.parameters()) / 1e6, 1),
           "lm_head_shape": list(W.shape)}
    for B in [int(x) for x in a.batches.split(",")]:
        for ctx in [int(x) for x in a.ctx.split(",")]:
            step = make_step(d, B, ctx, a.new)
            row = {"batch": B, "ctx": ctx, "eager_ms": timeit(step)}
            try:
                row["cudagraph_ms"] = timeit(graphed(step))
            except Exception as e:  # noqa: BLE001
                row["cudagraph_err"] = repr(e)[:200]
            res["draft"].append(row)
            print(row, flush=True)
            del step
            torch.cuda.empty_cache()
        x = torch.randn(B * (BLOCK - 1), W.shape[1], device=DEV, dtype=BF16)
        fn = lambda: (x @ W.t()).argmax(-1)  # noqa: E731
        row = {"batch": B, "rows": B * (BLOCK - 1), "eager_ms": timeit(fn), "cudagraph_ms": timeit(graphed(fn))}
        res["lm_head"].append(row)
        print(row, flush=True)
    write_json(out_dir() / "bench.json", res)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
