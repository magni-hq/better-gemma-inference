"""Modal-free helpers shared by the distillation scripts (shard IO, acceptance simulation, pins)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

TARGET = ("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d")
DRAFT = ("google/gemma-4-12B-it-assistant", "3b0b0a4a3b31b5556516329227fb55f275c23c9f")
DISTILL_ROOT = Path(os.environ.get("G4_DISTILL_ROOT", "/cache/distill"))
SLIDING_WINDOW = 1024  # both target and draft text configs


def out_dir() -> Path:
    p = Path(os.environ.get("G4_OUT_DIR", "."))
    p.mkdir(parents=True, exist_ok=True)
    return p


def ensure_pkg(module: str, requirement: str) -> None:
    """Import ``module`` or pip-install ``requirement`` into a throwaway dir of this container (never the image)."""
    try:
        __import__(module)
        return
    except ImportError:
        pass
    target = "/tmp/g4_pydeps"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", target, requirement], check=True)
    sys.path.insert(0, target)
    __import__(module)


def save_split(path: Path, seqs: list[dict]) -> dict:
    """seqs: dicts with prompt_ids, output_ids, kind (0 chat / 1 raw), finished (bool). One .npz per split."""
    import numpy as np

    lens = [len(s["prompt_ids"]) + len(s["output_ids"]) for s in seqs]
    offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lens)
    tokens = np.empty(int(offsets[-1]), dtype=np.int32)
    for s, o in zip(seqs, offsets[:-1]):
        ids = list(s["prompt_ids"]) + list(s["output_ids"])
        tokens[o:o + len(ids)] = ids
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, tokens=tokens, offsets=offsets,
             prompt_len=np.array([len(s["prompt_ids"]) for s in seqs], dtype=np.int32),
             kind=np.array([s["kind"] for s in seqs], dtype=np.int8),
             finished=np.array([bool(s["finished"]) for s in seqs], dtype=np.int8))
    out = [len(s["output_ids"]) for s in seqs]
    return {"n": len(seqs), "tokens": int(offsets[-1]), "response_tokens": int(sum(out)),
            "mean_prompt": round(float(np.mean([len(s["prompt_ids"]) for s in seqs])), 1),
            "mean_response": round(float(np.mean(out)), 1), "finished_frac": round(float(np.mean(
                [bool(s["finished"]) for s in seqs])), 4), "bytes": path.stat().st_size}


def load_split(path: Path) -> list[dict]:
    import numpy as np

    z = np.load(path)
    t, o, pl, kd = z["tokens"], z["offsets"], z["prompt_len"], z["kind"]
    return [{"ids": t[o[i]:o[i + 1]], "plen": int(pl[i]), "kind": int(kd[i])} for i in range(len(pl))]


def leading_matches(match_rows: list[list[bool]]) -> list[int]:
    """Per start position: number of consecutive draft steps (from depth 1) whose greedy token equals the target's.

    With teacher-forced token inputs and the draft's own hidden-state recurrence, step k's prediction is exactly the
    one serving makes whenever steps 1..k-1 were accepted, so the leading run IS the greedy chain's accepted length."""
    out = []
    for row in match_rows:
        n = 0
        for m in row:
            if not m:
                break
            n += 1
        out.append(n)
    return out


def chain_summary(leading: list[int], depth: int) -> dict:
    """Mean accepted draft tokens per verify step for a greedy chain capped at ``depth`` (+1 = tokens per step)."""
    if not leading:
        return {"n": 0}
    acc = [min(x, depth) for x in leading]
    mean = sum(acc) / len(acc)
    hist = [sum(1 for x in acc if x >= d) / len(acc) for d in range(1, depth + 1)]  # P(accept >= d)
    return {"n": len(acc), "depth": depth, "mean_accepted": round(mean, 4), "tokens_per_step": round(1 + mean, 4),
            "p_accept_ge_d": [round(h, 4) for h in hist]}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
