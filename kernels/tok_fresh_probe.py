"""Tokenizer cost of prompts not seen before (the serving case), hot loop vs after an idle gap (D-146).

``hybrid_tok_probe.py`` repeats each prompt, so fastokens' merge cache is warm; in serving every prompt is new text.
Every measurement uses its own prompts and its own tokenizer; worker processes differ in RAYON_NUM_THREADS.
    g4bench modal script --path kernels/tok_fresh_probe.py --max-usd 2 --execute
"""

from __future__ import annotations

import json
import os
import statistics as st
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO, REV = "google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d"
KW = {"truncation": True, "max_length": 262145, "add_special_tokens": True}


def prompts(tok, isl, n, rng):
    out = []
    for i in range(n):
        m, off = int(rng.randint(int(isl * 0.8), isl)), int(rng.randint(0, tok.vocab_size))
        text = tok.decode([(off + i + j) % tok.vocab_size for j in range(m)])
        out.append(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False))
    return out


def med(xs):
    return round(st.median(xs) * 1e3, 3)


def worker():
    import copy

    import numpy as np
    sys.path.insert(0, "/tmp/ft")
    from fastokens._compat import _TokenizerShim
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    hf = tok._tokenizer
    rng = np.random.RandomState(int(sys.argv[2]))
    res = {}
    for isl in (1024, 8192):
        for gap in (0.0, 0.03):
            for which in ("hf_encode", "fast_encode", "fast_batch1", "tok_call_fast", "tok_call_hf"):
                fast = _TokenizerShim(hf)
                t2 = copy.copy(tok)
                t2._tokenizer = fast
                f = {"hf_encode": lambda x: hf.encode(x, add_special_tokens=True).ids,
                     "fast_encode": lambda x: fast.encode(x, add_special_tokens=True).ids,
                     "fast_batch1": lambda x: fast.encode_batch([x], add_special_tokens=True)[0].ids,
                     "tok_call_fast": lambda x: t2(x, **KW)["input_ids"],
                     "tok_call_hf": lambda x: tok(x, **KW)["input_ids"]}[which]
                for x in prompts(tok, isl, 6, rng):
                    f(x)
                ts = []
                for x in prompts(tok, isl, 24, rng):
                    if gap:
                        time.sleep(gap)
                    t0 = time.perf_counter()
                    f(x)
                    ts.append(time.perf_counter() - t0)
                res[f"{isl}:{which}:{'idle30ms' if gap else 'hot'}"] = med(ts)
    print("W " + json.dumps(res), flush=True)


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", "/tmp/ft", "fastokens==0.3.6"])
    res = {"cpus": len(os.sched_getaffinity(0))}
    for i, (name, env) in enumerate((("default", {}), ("rayon1", {"RAYON_NUM_THREADS": "1"}),
                                     ("rayon2", {"RAYON_NUM_THREADS": "2"}))):
        p = subprocess.run([sys.executable, __file__, "--worker", str(i + 11)], env={**os.environ, **env},
                           capture_output=True, text=True)
        for line in p.stdout.splitlines():
            if line.startswith("W "):
                res[name] = json.loads(line[2:])
        if name not in res:
            res[name] = p.stderr[-800:]
    print("RESULT", json.dumps(res), flush=True)
    out = Path(os.environ.get("G4_OUT_DIR", tempfile.gettempdir()))
    out.mkdir(parents=True, exist_ok=True)
    (out / "tok_fresh_probe.json").write_text(json.dumps(res))


if __name__ == "__main__":
    worker() if "--worker" in sys.argv else main()
