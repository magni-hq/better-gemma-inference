"""Read ``g4bench spec_stats: {json}`` lines (image patch spec_stats, ``G4_SPEC_STATS=1``) from a run's server logs.

    python -m g4bench.spec_stats_report <run dir | server.log> [--json] [--segments]

Each server.log holds cumulative snapshots of one server process; the last one per file is that server's total, and
totals of different files (different servers) add. ``--segments`` also prints the deltas between consecutive
snapshots of each file (one per idle gap, i.e. roughly one per benchmark point).

Derived numbers (per (request, step) pair that verified >= 1 draft token):
  * tokens/step = mean accepted + 1 (the correction / bonus token).
  * P(rej) = share of pairs with a rejection; P(rank r | rej) = the target's token at the first rejected depth is the
    draft's rank-r candidate there (exact BF16 rescored logits; rank 1 should never occur).
  * sibling gain (the requested estimate) = P(rej) x P(rank in set | rej), in tokens/step: with a leaf sibling for
    those ranks at every depth, each hit verifies one more token (the target's token at the next depth). A sibling
    with its own continuation chain gains more per hit; a tree also costs verify width (not modelled here).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Iterable

PREFIX = "g4bench spec_stats: "
ADD_KEYS = ("steps", "req_steps", "drafted", "accepted", "all_accepted", "rank_na", "draft_mismatch")
ADD_LISTS = ("accept_len_hist", "num_drafts_hist", "first_reject_hist", "depth_offered", "depth_reached",
             "depth_accepted", "rank_hist", "rank_by_depth")


def parse_lines(text: str) -> list[dict[str, Any]]:
    out = []
    for line in text.splitlines():
        i = line.find(PREFIX)
        if i < 0:
            continue
        try:
            out.append(json.loads(line[i + len(PREFIX):].strip()))
        except json.JSONDecodeError:
            continue   # a line cut by the log rotation / process kill
    return out


def find_logs(path: pathlib.Path) -> list[pathlib.Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("server.log") if p.is_file())


def _add(a, b):
    """Element-wise sum of (nested) count lists of possibly different lengths; None/missing counts as 0."""
    if isinstance(a, list) or isinstance(b, list):
        a, b = a or [], b or []
        return [_add(a[i] if i < len(a) else None, b[i] if i < len(b) else None) for i in range(max(len(a), len(b)))]
    return (a or 0) + (b or 0)


def _neg(a):
    return [_neg(x) for x in a] if isinstance(a, list) else -(a or 0)


def merge(snaps: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Sum the counters of independent servers' final snapshots (p1 means weighted by their counts)."""
    out: dict[str, Any] = {}
    p1w = {"accepted": [0.0, 0], "rejected": [0.0, 0]}
    p1h: dict[str, list] = {}
    depth_w: dict[str, list] = {}
    for s in snaps:
        for k in ADD_KEYS:
            out[k] = out.get(k, 0) + int(s.get(k, 0))
        for k in ADD_LISTS:
            out[k] = _add(out.get(k, []), s.get(k, []))
        out["max_depth"] = max(out.get("max_depth", 0), int(s.get("max_depth", 0)))
        out["rank_buckets"] = s.get("rank_buckets", out.get("rank_buckets"))
        for key in ("accepted", "rejected"):
            n = int((s.get("p1_n") or {}).get(key, 0))
            m = s.get(f"p1_mean_{key}")
            if n and m is not None:
                p1w[key][0] += m * n
                p1w[key][1] += n
            p1h[key] = _add(p1h.get(key, []), (s.get("p1_hist") or {}).get(key, []))
            means = (s.get("p1_by_depth") or {}).get(key, [])
            cnts = (s.get("p1_depth_n") or {}).get(key, [])
            w = depth_w.setdefault(key, [])
            for j, (mj, cj) in enumerate(zip(means, cnts)):
                while len(w) <= j:
                    w.append([0.0, 0])
                if mj is not None and cj:
                    w[j][0] += mj * cj
                    w[j][1] += cj
    out["p1_n"] = {k: v[1] for k, v in p1w.items()}
    for k, (sm, n) in p1w.items():
        out[f"p1_mean_{k}"] = sm / n if n else None
    out["p1_hist"] = p1h
    out["p1_by_depth"] = {k: [sm / n if n else None for sm, n in w] for k, w in depth_w.items()}
    out["p1_depth_n"] = {k: [n for _, n in w] for k, w in depth_w.items()}
    return out


def diff(new: dict[str, Any], old: dict[str, Any]) -> dict[str, Any]:
    """Counter delta between two cumulative snapshots of one server (p1 fields: histogram deltas only)."""
    out: dict[str, Any] = {"max_depth": new.get("max_depth"), "rank_buckets": new.get("rank_buckets")}
    for k in ADD_KEYS:
        out[k] = int(new.get(k, 0)) - int(old.get(k, 0))
    for k in ADD_LISTS:
        out[k] = _add(new.get(k, []), _neg(old.get(k, [])))
    out["p1_hist"] = {k: _add((new.get("p1_hist") or {}).get(k, []), _neg((old.get("p1_hist") or {}).get(k, [])))
                      for k in ("accepted", "rejected")}
    out["p1_n"] = {k: sum(v) for k, v in out["p1_hist"].items()}
    return out


def _ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def derive(s: dict[str, Any]) -> dict[str, Any]:
    rs = s.get("req_steps", 0)
    acc = s.get("accepted", 0)
    rej = rs - s.get("all_accepted", 0)
    tok_step = _ratio(acc + rs, rs)
    rank = s.get("rank_hist") or [0, 0, 0, 0, 0]
    n_rank = sum(rank)
    p_rej = _ratio(rej, rs)
    cond = {
        "rank1": _ratio(rank[0], n_rank), "rank2": _ratio(rank[1], n_rank),
        "rank<=4": _ratio(rank[0] + rank[1] + rank[2], n_rank),
        "rank<=8": _ratio(rank[0] + rank[1] + rank[2] + rank[3], n_rank), ">8": _ratio(rank[4], n_rank),
    }

    def gain(key):
        if p_rej is None or cond[key] is None:
            return None
        g = p_rej * cond[key]
        return {"tokens_per_step": g, "relative": _ratio(g, tok_step) if tok_step else None}

    reached, offered, accd = s.get("depth_reached", []), s.get("depth_offered", []), s.get("depth_accepted", [])
    p1h = s.get("p1_hist") or {}
    ha, hr = p1h.get("accepted", []), p1h.get("rejected", [])
    calib = [_ratio(x, x + y) for x, y in zip(ha, hr)]
    by_depth_hits = []
    for row in s.get("rank_by_depth", []):
        n = sum(row)
        by_depth_hits.append({"n": n, "rank2": _ratio(row[1], n), "rank<=4": _ratio(row[0] + row[1] + row[2], n)})
    return {
        "req_steps": rs, "steps": s.get("steps", 0), "mean_drafts": _ratio(s.get("drafted", 0), rs),
        "mean_accepted": _ratio(acc, rs), "tokens_per_step": tok_step, "p_first_rejection": p_rej,
        "rank_given_rejection": cond, "rank_samples": n_rank, "rank_na": s.get("rank_na", 0),
        "draft_mismatch": s.get("draft_mismatch", 0),
        "gain_rank2_sibling": gain("rank2"), "gain_rank<=4_siblings": gain("rank<=4"),
        "gain_rank<=8_siblings": gain("rank<=8"),
        "accept_cond_by_depth": [_ratio(a, r) for a, r in zip(accd, reached)],
        "accept_uncond_by_depth": [_ratio(a, o) for a, o in zip(accd, offered)],
        "rank_by_depth": by_depth_hits,
        "p1_mean_accepted": s.get("p1_mean_accepted"), "p1_mean_rejected": s.get("p1_mean_rejected"),
        "p1_accept_rate_by_bin": calib,
    }


def _f(x, pct=False, nd=3):
    if x is None:
        return "-"
    return f"{100 * x:.1f}%" if pct else f"{x:.{nd}f}"


def render(name: str, s: dict[str, Any]) -> str:
    d = derive(s)
    L = [f"== {name}: {d['steps']} steps, {d['req_steps']} request-steps"]
    if not d["req_steps"]:
        return "\n".join(L + ["   (no drafted steps)"])
    L.append(f"   drafts/step {_f(d['mean_drafts'], nd=2)}  accepted/step {_f(d['mean_accepted'], nd=2)}  "
             f"tokens/step {_f(d['tokens_per_step'], nd=2)}  P(first rejection) {_f(d['p_first_rejection'], True)}")
    L.append(f"   accepted-length hist (0..{s.get('max_depth')}): {s.get('accept_len_hist')}")
    L.append(f"   drafts-per-step hist:            {s.get('num_drafts_hist')}")
    L.append(f"   first-rejection depth hist:      {s.get('first_reject_hist')}  (all accepted: "
             f"{s.get('all_accepted')})")
    L.append("   P(accept depth j | reached j):   " + " ".join(_f(x, True) for x in d["accept_cond_by_depth"]))
    L.append("   P(accept depth j | drafted j):   " + " ".join(_f(x, True) for x in d["accept_uncond_by_depth"]))
    c = d["rank_given_rejection"]
    L.append(f"   target rank at first rejection (n={d['rank_samples']}, no candidates {d['rank_na']}): "
             f"1 {_f(c['rank1'], True)} | 2 {_f(c['rank2'], True)} | <=4 {_f(c['rank<=4'], True)} | "
             f"<=8 {_f(c['rank<=8'], True)} | >8 {_f(c['>8'], True)}   raw {s.get('rank_hist')}")
    if d["draft_mismatch"]:
        L.append(f"   WARNING: rank-1 candidate != verified draft token on {d['draft_mismatch']} rejections")
    for key, label in (("gain_rank2_sibling", "rank-2 sibling"), ("gain_rank<=4_siblings", "rank<=4 siblings"),
                       ("gain_rank<=8_siblings", "rank<=8 siblings")):
        g = d[key]
        if g:
            L.append(f"   expected gain, {label} at every depth: +{g['tokens_per_step']:.3f} tokens/step "
                     f"({_f(g['relative'], True)} of tokens/step; leaf-sibling lower bound, verify cost excluded)")
    L.append("   P(rank2 | first rej at depth j): " + " ".join(_f(x["rank2"], True) for x in d["rank_by_depth"]))
    L.append("   P(<=4   | first rej at depth j): " + " ".join(_f(x["rank<=4"], True) for x in d["rank_by_depth"]))
    if d["p1_mean_accepted"] is not None or d["p1_mean_rejected"] is not None:
        L.append(f"   draft top-1 prob: accepted mean {_f(d['p1_mean_accepted'])}, rejected mean "
                 f"{_f(d['p1_mean_rejected'])}")
        L.append("   P(accept | p1 decile 0..9):      " + " ".join(_f(x, True) for x in d["p1_accept_rate_by_bin"]))
    return "\n".join(L)


def collect(path: pathlib.Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any] | None]:
    per_file = {}
    for log in find_logs(path):
        snaps = parse_lines(log.read_text(encoding="utf-8", errors="replace"))
        if snaps:
            per_file[str(log)] = snaps
    total = merge(v[-1] for v in per_file.values()) if per_file else None
    return per_file, total


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path", type=pathlib.Path, help="run directory (searched for server.log) or one log file")
    ap.add_argument("--json", action="store_true", help="print the merged totals + derived numbers as JSON")
    ap.add_argument("--segments", action="store_true", help="also print deltas between consecutive snapshots")
    a = ap.parse_args(argv)
    per_file, total = collect(a.path)
    if total is None:
        print(f"no '{PREFIX.strip()}' lines under {a.path} (config without G4_SPEC_STATS=1?)", file=sys.stderr)
        return 1
    if a.json:
        print(json.dumps({"total": total, "derived": derive(total), "files": {k: v[-1] for k, v in per_file.items()}},
                         indent=1))
        return 0
    for name, snaps in per_file.items():
        print(render(name, snaps[-1]))
        if a.segments:
            prev: dict[str, Any] = {}
            for i, s in enumerate(snaps):
                dlt = diff(s, prev)
                prev = s
                if dlt["req_steps"] > 0:
                    print(render(f"{name} segment {i}", dlt))
    if len(per_file) > 1:
        print(render(f"TOTAL over {len(per_file)} server logs", total))
    return 0


if __name__ == "__main__":
    sys.exit(main())
