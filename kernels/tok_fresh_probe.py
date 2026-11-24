"""Tokenizer cost of prompts not seen before (the serving case), hot loop vs after an idle gap (D-146).

``hybrid_tok_probe.py`` repeats each prompt, so fastokens' merge cache is warm; in serving every prompt is new text.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO, REV = "google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d"


def prompts(isl, n, seed):
    import numpy as np
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    rng = np.random.RandomState(seed)
    out = []
    for i in range(n):
        m, off = int(rng.randint(int(isl * 0.8), isl)), int(rng.randint(0, tok.vocab_size))
        text = tok.decode([(off + i + j) % tok.vocab_size for j in range(m)])
        out.append(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False))
    return out


def med(xs):
    return round(st.median(xs) * 1e3, 3)


def main():
    cpus = len(os.sched_getaffinity(0))
    data = {isl: [prompts(isl, 40, s) for s in range(4)] for isl in (1024, 8192)}
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", "/tmp/ft", "fastokens==0.3.6"])
    sys.path.insert(0, "/tmp/ft")
    import tokenizers
    from fastokens._compat import _TokenizerShim
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    hf = tok._tokenizer
    assert isinstance(hf, tokenizers.Tokenizer)
    kw = {"truncation": True, "max_length": 262145, "add_special_tokens": True}
    res = {"cpus": cpus, "pip": r.returncode, "rayon": os.environ.get("RAYON_NUM_THREADS")}
    for isl, sets in data.items():
        row = {}
        for name, gap in (("hot", 0.0), ("idle30ms", 0.03)):
            for which in ("hf_encode", "fast_encode", "tok_call_fast", "tok_call_fast_seen"):
                fast = _TokenizerShim(hf)
                if which.startswith("tok_call"):
                    import copy

                    t2 = copy.copy(tok)
                    t2._tokenizer = fast
                    f = lambda x: t2(x, **kw)["input_ids"]  # noqa: E731
                elif which == "fast_encode":
                    f = lambda x: fast.encode(x, add_special_tokens=True).ids  # noqa: E731
                else:
                    f = lambda x: hf.encode(x, add_special_tokens=True).ids  # noqa: E731
                for x in sets[0][:8]:
                    f(x)
                if which.endswith("seen"):
                    for x in sets[1]:
                        f(x)
                ts = []
                for x in sets[1]:
                    if gap:
                        time.sleep(gap)
                    t0 = time.perf_counter()
                    f(x)
                    ts.append(time.perf_counter() - t0)
                row[f"{which}:{name}"] = med(ts)
        res[isl] = row
    print("RESULT", json.dumps(res), flush=True)
    out = Path(os.environ.get("G4_OUT_DIR", tempfile.gettempdir()))
    out.mkdir(parents=True, exist_ok=True)
    (out / "tok_fresh_probe.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
