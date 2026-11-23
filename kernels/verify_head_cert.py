"""Kernel lab: can a quantized scan + exact BF16 rescore replace the TARGET's verify LM head without changing outputs?

The target head is the tied 262144 x 3840 BF16 embedding (2 GB read per verify forward, ~1.4-1.5 ms). Greedy
verification (D-008: the client sends temperature 0) needs only the argmax per logits row, so a cheap quantized scan
could shortlist candidates and an exact BF16 rescore pick the winner -- IF a rigorous certificate proves no token
outside the shortlist can win. Bound per token j: |l_j - q_j| <= r_j with
    weight-only:  r_j = ||x|| * ||w_j - w^_j||                       (Cauchy-Schwarz)
    + act quant:  r_j += ||x - x^|| * ||w^_j||
    blocked:      the same per 128-wide block, summed (never looser).
A row is certified when max(exact l over the top-K by upper bound) > (K+1)-th upper bound + slack (slack covers BF16
rounding of the logits and the softcap). The "exact bounded" variant rescores every token whose upper bound reaches
the best lower bound; its count C per row is the rescore work.

Phase A (needs real hidden states): vLLM offline (in-process, eager) greedy-generates from random-token chat prompts
(as the benchmark) and a few natural prompts; a forward pre-hook on the logits processor records every hidden row the
head sees. Saved to /cache/hf/g4data/verify_head_hidden.pt and reused by later runs (--reuse).
Phase B: timings under CUDA graphs: cuBLAS BF16 head, FP8xFP8 torch._scaled_mm, INT8 torch._int_mm, torch.topk.

    g4bench modal script --path kernels/verify_head_cert.py --execute [-- --reuse]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path

import torch

V, D = 262144, 3840
HIDDEN_PATH = Path(os.environ.get("HF_HOME", "/cache/hf")) / "g4data" / "verify_head_hidden.pt"
OUT = Path(os.environ.get("G4_OUT_DIR", "."))
RESULTS: dict = {}


def emit(key, val):
    RESULTS[key] = val
    print(json.dumps({key: val}), flush=True)
    (OUT / "verify_head_cert.json").write_text(json.dumps(RESULTS, indent=1))


def target_path() -> Path:
    from huggingface_hub import snapshot_download
    sys.path.insert(0, "src")
    from g4bench.config import load_pins
    m = load_pins()["model"]["target"]
    return Path(snapshot_download(m["repo"], revision=m["revision"], local_files_only=True))


def load_head(root: Path, dev) -> tuple[torch.Tensor, float | None]:
    from safetensors import safe_open
    cfg = json.loads((root / "config.json").read_text())
    cap = cfg.get("final_logit_softcapping", cfg.get("text_config", {}).get("final_logit_softcapping"))
    idx = root / "model.safetensors.index.json"
    if idx.exists():
        wm = json.loads(idx.read_text())["weight_map"]
    else:
        with safe_open(str(root / "model.safetensors"), framework="pt", device="cpu") as f:
            wm = {n: "model.safetensors" for n in f.keys()}
    names = [n for n in wm if n.endswith("lm_head.weight")] + [n for n in wm if "embed_tokens.weight" in n
                                                                and "vision" not in n and "audio" not in n]
    for n in names:
        with safe_open(str(root / wm[n]), framework="pt", device="cpu") as f:
            if list(f.get_slice(n).get_shape()) == [V, D]:
                emit("head_tensor", n)
                return f.get_tensor(n).to(dev, torch.bfloat16).contiguous(), cap
    raise RuntimeError(f"no [{V},{D}] head in {names}")


def capture_hidden(root: Path, n_random: int, n_natural: int, gen: int) -> torch.Tensor:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    from vllm import LLM, SamplingParams
    rows: list[torch.Tensor] = []

    def install(model):
        lp = [m for _, m in model.named_modules() if type(m).__name__ == "LogitsProcessor"]
        assert lp, "no LogitsProcessor module"

        def pre(_mod, args):
            rows.append(args[1].detach().to("cpu", torch.bfloat16).clone())
        lp[0].register_forward_pre_hook(pre)
        return type(lp[0]).__name__

    kw = dict(model=str(root), enforce_eager=True, max_model_len=4096, gpu_memory_utilization=0.45,
              enable_prefix_caching=False, seed=0)
    try:
        llm = LLM(**kw, limit_mm_per_prompt={"image": 0, "audio": 0})
    except Exception as e:  # noqa: BLE001
        print("limit_mm retry:", repr(e)[:300], flush=True)
        llm = LLM(**kw)
    print("hook:", llm.apply_model(install), flush=True)
    tok = llm.get_tokenizer()
    rng = random.Random(0)
    prompts = []
    for _ in range(n_random):   # like the benchmark's random dataset: random ids, decoded, chat template
        ids = [rng.randrange(1000, 250000) for _ in range(rng.randrange(820, 1024))]
        prompts.append(tok.apply_chat_template([{"role": "user", "content": tok.decode(ids)}], tokenize=False,
                                               add_generation_prompt=True))
    natural = ["Write a detailed story about a lighthouse keeper who finds a message in a bottle.",
               "Explain how a CPU pipeline works, including hazards and branch prediction.",
               "Write a Python function that parses a CSV file and computes per-column statistics, with tests.",
               "Summarize the causes and consequences of the French Revolution.",
               "Describe the process of photosynthesis step by step for a high-school student.",
               "Compose a long poem about the sea in the style of a sailor's song.",
               "Give a step-by-step derivation of the quadratic formula and three worked examples.",
               "Plan a two-week trip through Japan with daily itineraries and budget tips."]
    for p in natural[:n_natural]:
        prompts.append(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                               add_generation_prompt=True))
    sp = SamplingParams(temperature=0.0, max_tokens=gen, ignore_eos=True)
    t0 = time.time()
    llm.generate(prompts, sp, use_tqdm=False)
    H = torch.cat(rows, 0)
    emit("capture", {"prompts": len(prompts), "rows": int(H.shape[0]), "s": round(time.time() - t0, 1)})
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return H


# ------------------------------------------------------------------------------------------------ quantizers
def q_fp8_row(W):
    s = (W.float().abs().amax(1, keepdim=True) / 448.0).clamp_min(1e-12)
    return ((W.float() / s).to(torch.float8_e4m3fn).float() * s)


def q_int8_row(W, group: int = 0):
    Wf = W.float() if not group else W.float().view(W.shape[0], -1, group)
    s = (Wf.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-12)
    return (torch.round(Wf / s).clamp(-127, 127) * s).view(W.shape)


def blocknorm(E, B=128):   # [R, D] -> [R, D/B] per-block L2 norms
    return E.float().view(E.shape[0], -1, B).norm(dim=-1)


def analyze(H, W, cap, schemes, ks, slack, chunk=128):
    dev = W.device
    Wf = W.float()
    stats = {}
    for name, (wq, xq) in schemes.items():
        What = wq(W)                                    # fp32 [V, D] dequantized
        E = Wf - What
        en, enb = E.norm(dim=1), blocknorm(E)           # [V], [V, 30]
        wn, wnb = What.norm(dim=1), blocknorm(What)
        del E
        acc = {f"cert_k{k}": 0 for k in ks} | {f"certb_k{k}": 0 for k in ks}
        Cs, Cbs, ratio, tops, gap12 = [], [], [], [], []
        n = 0
        for i in range(0, H.shape[0], chunk):
            x = H[i:i + chunk].to(dev).float()
            xh = xq(x) if xq else x
            l = x @ Wf.t()                                # exact (fp32) logits
            q = xh @ What.t()
            r = x.norm(dim=1, keepdim=True) * en[None]
            rb = blocknorm(x) @ enb.t()
            if xq:
                dx = x - xh
                r = r + dx.norm(dim=1, keepdim=True) * wn[None]
                rb = rb + blocknorm(dx) @ wnb.t()
            for tag, rr, CC in (("", r, Cs), ("b", rb, Cbs)):
                U, L = q + rr, q - rr
                lb = L.max(1, keepdim=True).values
                CC.append(((U >= lb - slack).sum(1)).cpu())
                top = torch.topk(U, max(ks) + 1, dim=1)
                ex = l.gather(1, top.indices)
                for k in ks:
                    best = ex[:, :k].max(1).values
                    acc[f"cert{tag}_k{k}"] += int((best > top.values[:, k] + slack).sum())
            t2 = torch.topk(l, 2, dim=1).values
            tops.append(t2[:, 0].cpu())
            gap12.append((t2[:, 0] - t2[:, 1]).cpu())
            ratio.append(((l - q).abs() / rb.clamp_min(1e-9)).amax(1).cpu())   # must be <= 1
            n += x.shape[0]
        del What
        C, Cb = torch.cat(Cs).float(), torch.cat(Cbs).float()
        qs = torch.tensor([0.5, 0.9, 0.99])
        stats[name] = {
            "rows": n, **{k: round(v / n, 4) for k, v in acc.items()},
            "C_quantiles_p50_p90_p99": C.quantile(qs).tolist(), "Cb_quantiles": Cb.quantile(qs).tolist(),
            "C_max": float(C.max()), "Cb_max": float(Cb.max()),
            "Cb_le": {t: round(float((Cb <= t).float().mean()), 4) for t in (16, 64, 256, 1024)},
            "max_err_over_bound": float(torch.cat(ratio).max()),
            "rel_weight_err": float((en / Wf.norm(dim=1)).mean()),
        }
        print(json.dumps({name: stats[name]}), flush=True)
    t = torch.cat(tops)
    g = torch.cat(gap12)
    xn = H.float().norm(dim=1)
    stats["context"] = {"top1_logit_p10_p50_p90": t.quantile(torch.tensor([.1, .5, .9])).tolist(),
                        "gap12_p10_p50_p90": g.quantile(torch.tensor([.1, .5, .9])).tolist(),
                        "x_norm_p50": float(xn.median()), "w_norm_p50": float(Wf.norm(dim=1).median()),
                        "softcap": cap}
    return stats


# ------------------------------------------------------------------------------------------------ timing
def gtime(fn, iters=50):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return round(a.elapsed_time(b) / iters * 1000, 1)   # us


def timings(W, ms):
    import torch.nn.functional as F
    dev = W.device
    s = (W.float().abs().amax(1) / 448.0).clamp_min(1e-12)
    W8 = (W.float() / s[:, None]).to(torch.float8_e4m3fn)
    Wi = torch.round(W.float() / (W.float().abs().amax(1, keepdim=True) / 127)).clamp(-127, 127).to(torch.int8)
    out = {}
    for m in ms:
        x = torch.randn(m, D, device=dev, dtype=torch.bfloat16)
        row = {"bf16_head": gtime(lambda: F.linear(x, W))}
        x8 = x.to(torch.float8_e4m3fn)
        one = torch.ones((), device=dev)
        for tag, kw in (("fp8_rowwise", dict(scale_a=torch.ones(m, 1, device=dev), scale_b=s[None, :].contiguous())),
                        ("fp8_tensor", dict(scale_a=one, scale_b=one))):
            try:
                row[tag] = gtime(lambda: torch._scaled_mm(x8, W8.t(), out_dtype=torch.bfloat16, **kw))
            except Exception as e:  # noqa: BLE001
                row[tag] = repr(e)[:120]
        try:
            xi = torch.randint(-127, 127, (max(m, 17), D), device=dev, dtype=torch.int8)
            row["int8_mm(M>=17)"] = gtime(lambda: torch._int_mm(xi, Wi.t()))
        except Exception as e:  # noqa: BLE001
            row["int8_mm(M>=17)"] = repr(e)[:120]
        lg = torch.randn(m, V, device=dev, dtype=torch.bfloat16)
        row["topk64_bf16"] = gtime(lambda: torch.topk(lg, 64, dim=1))
        out[m] = row
        print(json.dumps({"M": m, **row}), flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--n-random", type=int, default=24)
    ap.add_argument("--n-natural", type=int, default=8)
    ap.add_argument("--gen", type=int, default=320)
    ap.add_argument("--max-rows", type=int, default=6144)
    ap.add_argument("--ks", default="32,64,256")
    ap.add_argument("--slack", type=float, default=0.5)
    ap.add_argument("--ms", default="1,8,32,100,176,320,512")
    ap.add_argument("--skip-timing", action="store_true")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    emit("gpu", torch.cuda.get_device_name())
    root = target_path()
    if a.reuse and HIDDEN_PATH.exists():
        H = torch.load(HIDDEN_PATH)
    else:
        H = capture_hidden(root, a.n_random, a.n_natural, a.gen)
        HIDDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(H, HIDDEN_PATH)
    g = torch.Generator().manual_seed(0)
    if H.shape[0] > a.max_rows:
        H = H[torch.randperm(H.shape[0], generator=g)[:a.max_rows]]
    W, cap = load_head(root, dev)
    fp8x = lambda x: q_fp8_row(x)   # noqa: E731  per-row FP8 activations
    int8x = lambda x: q_int8_row(x)  # noqa: E731
    schemes = {"fp8row_w": (q_fp8_row, None), "int8row_w": (q_int8_row, None),
               "int8g128_w": (lambda w: q_int8_row(w, 128), None),
               "fp8row_w_fp8x": (q_fp8_row, fp8x), "int8row_w_int8x": (q_int8_row, int8x)}
    emit("cert", analyze(H, W, cap, schemes, [int(k) for k in a.ks.split(",")], a.slack))
    if not a.skip_timing:
        gc.collect()
        torch.cuda.empty_cache()
        emit("timing_us", timings(W, [int(m) for m in a.ms.split(",")]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
