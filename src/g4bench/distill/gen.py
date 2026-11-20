"""Generate the target's greedy responses to general prompts (vLLM, no speculation) for draft self-distillation.

Prompts: HuggingFaceH4/ultrachat_200k (MIT), first user turn (``prompt`` column); train prompts from ``train_sft``,
held-out eval prompts from ``test_sft`` (disjoint conversations). Never benchmark prompts, never random tokens.
A fraction ``--raw-frac`` is fed as raw text without the chat template (the serving benchmark hits /v1/completions
with raw prompts), the rest through the target's chat template with the generation prompt.

Output (Volume): <root>/data/<tag>/{train,eval}.npz (prompt + response token ids, prompt lengths, kind, finished)
and meta.json; a copy of meta.json goes to $G4_OUT_DIR.

    g4bench modal script --path src/g4bench/distill/gen.py --max-usd 4 --execute -- --tag uc1 --n-train 16000
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from g4bench.distill.common import DISTILL_ROOT, TARGET, ensure_pkg, out_dir, save_split, write_json  # noqa: E402

DATASET = "HuggingFaceH4/ultrachat_200k"
DATASET_REV = "8049631c405ae6576f93f445c6b8166f76f5505a"  # HF main @ 2026-11-20, licence MIT
FILES = {"train": "data/train_sft-00000-of-00003-a3ecf92756993583.parquet",
         "eval": "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet"}


def read_prompts(split: str) -> list[str]:
    ensure_pkg("pyarrow", "pyarrow==26.0.1")
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(DATASET, FILES[split], repo_type="dataset", revision=DATASET_REV)
    col = pq.read_table(p, columns=["prompt"]).column("prompt").to_pylist()
    return [x for x in col if isinstance(x, str) and x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-train", type=int, default=16000)
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-prompt", type=int, default=1536)
    ap.add_argument("--raw-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    a = ap.parse_args()

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    tpath = snapshot_download(TARGET[0], revision=TARGET[1])
    tok = AutoTokenizer.from_pretrained(tpath)
    rng = random.Random(a.seed)
    jobs = []  # (split, kind, prompt ids)
    for split, n in (("train", a.n_train), ("eval", a.n_eval)):
        prompts = read_prompts(split)
        rng.shuffle(prompts)
        picked = 0
        for text in prompts:
            if picked >= n:
                break
            raw = rng.random() < a.raw_frac
            if raw:
                ids = tok(text)["input_ids"]  # adds <bos>
            else:
                s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                            add_generation_prompt=True)
                ids = tok(s, add_special_tokens=False)["input_ids"]  # template already starts with <bos>
            if not 4 <= len(ids) <= a.max_prompt:
                continue
            jobs.append((split, int(raw), ids))
            picked += 1
    print(f"prompts: {len(jobs)}", flush=True)

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(model=tpath, tokenizer=tpath, dtype="bfloat16", max_model_len=a.max_prompt + a.max_tokens + 16,
              gpu_memory_utilization=0.90, max_num_seqs=a.max_num_seqs, enable_prefix_caching=False, seed=0,
              limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0})
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens)
    t0 = time.time()
    outs = llm.generate([TokensPrompt(prompt_token_ids=j[2]) for j in jobs], sp, use_tqdm=False)
    gen_s = time.time() - t0
    seqs = {"train": [], "eval": []}
    for (split, kind, ids), o in zip(jobs, outs):
        c = o.outputs[0]
        seqs[split].append({"prompt_ids": ids, "output_ids": list(c.token_ids), "kind": kind,
                            "finished": c.finish_reason == "stop"})
    root = DISTILL_ROOT / "data" / a.tag
    meta = {"tag": a.tag, "dataset": DATASET, "dataset_revision": DATASET_REV, "dataset_licence": "MIT",
            "files": FILES, "target": TARGET, "args": vars(a), "generate_s": round(gen_s, 1),
            "out_tok_s": round(sum(len(o.outputs[0].token_ids) for o in outs) / gen_s, 1),
            "sampling": "greedy (temperature 0), vLLM default stop ids from generation_config, no speculation"}
    for split in ("train", "eval"):
        meta[split] = save_split(root / f"{split}.npz", seqs[split])
    write_json(root / "meta.json", meta)
    write_json(out_dir() / "meta.json", meta)
    # a few decoded samples for a human sanity check (small)
    write_json(out_dir() / "samples.json", [{"kind": s["kind"], "prompt": tok.decode(s["prompt_ids"])[-400:],
                                             "response": tok.decode(s["output_ids"])[:600]} for s in seqs["eval"][:6]])
    print({k: meta[k] for k in ("generate_s", "out_tok_s", "train", "eval")}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
