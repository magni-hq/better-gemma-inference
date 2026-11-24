"""Offline estimate of confidence-ranked ("adaptive") verification from a spec_stats raw trace (D-148; pure numpy).

    python kernels/adaptive_sim.py <run dir | server.log> --reqs 64 --k 8 [--base 4] [--verify-ms A B --pass-ms P]

Reads ``g4bench spec_trace:`` lines (image patch spec_stats, G4_SPEC_STATS_TRACE=1) of a run that drafts and verifies
a deep uniform chain. Per step with ``reqs`` verifying requests of exactly ``k`` drafts each: accepted length a
(censored at k) and the draft's rank-1 probability per depth. A policy admits n_i <= K drafts of request i and keeps
min(a_i, n_i): uniform (n_i = d) or the best ``total`` slots of the step by survival (cumprod of the probabilities, raw
or through a per-depth isotonic table fitted on the other half of the steps). Nothing in the ranking uses a_i.
Not modelled: the steps a policy would actually start from (the trace has its own step starts), batch changes.
Cost: decode step = A + B * rows + passes * P ms, plus O ms of other (prefill) time per step-token of one request.
"""

import argparse
import importlib.util
import pathlib
import sys

import numpy as np


def load_trace(path):
    mod_path = pathlib.Path(__file__).resolve().parents[1] / "src/g4bench/patches/spec_stats.py"
    spec = importlib.util.spec_from_file_location("spec_stats", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    p = pathlib.Path(path)
    for f in [p] if p.is_file() else sorted(p.rglob("server.log")):
        with f.open(encoding="utf-8", errors="replace") as fh:
            yield from mod.read_trace(fh)


def select(steps, reqs, k):
    """-> (a [S, R], p [S, R, k]) of the steps with exactly ``reqs`` rows that all verified k drafts."""
    A, P = [], []
    for s in steps:
        if len(s) == reqs and (s[:, 1].astype(int) - 1 + s[:, 2] == k).all():
            A.append(s[:, 1].astype(np.int64) - 1)
            P.append(s[:, 3:3 + k].astype(np.float64) / 65535.0)
    return np.array(A), np.array(P)


def isotonic(x, y, bins=64):
    """Monotone (pool-adjacent-violators) map of x -> P(y = 1) on equal-count bins; returns a callable."""
    o = np.argsort(x)
    v, w, c = [], [], []
    for a, b in zip(np.array_split(x[o], bins), np.array_split(y[o], bins)):
        if not len(a):
            continue
        v.append(float(b.mean()))
        w.append(len(b))
        c.append([float(a.mean())])
        while len(v) > 1 and v[-2] >= v[-1]:
            m = (v[-2] * w[-2] + v[-1] * w[-1]) / (w[-2] + w[-1])
            c[-2] += c[-1]
            w[-2] += w[-1]
            v[-2] = m
            del v[-1], w[-1], c[-1]
    cx = np.concatenate(c)
    cy = np.concatenate([np.full(len(q), m) for q, m in zip(c, v)])
    return lambda t: np.interp(t, cx, cy)


def calibrate(A, P):
    """Per-depth tables P(accept depth j | reached j, p_j)."""
    out = []
    for j in range(P.shape[2]):
        m = A >= j
        out.append(isotonic(P[..., j][m], (A[m] > j).astype(float)))
    return out


def ranked(A, S, total):
    """Admit per step the ``total`` best slots of survival S [steps, R, K]; -> (accepted, admitted per request)."""
    n_s, R, K = S.shape
    flat = S.reshape(n_s, -1)
    if total >= R * K:
        adm = np.full((n_s, R), K)
    else:
        win = np.argpartition(-flat, total - 1, axis=1)[:, :total]
        mask = np.zeros_like(flat, bool)
        np.put_along_axis(mask, win, True, 1)
        adm = mask.reshape(n_s, R, K).sum(2)
    return np.minimum(A, adm), adm


def survival(P):
    """cumprod, made strictly decreasing along a request (the server ranks (survival, shallower first))."""
    return np.cumprod(np.clip(P, 1e-9, 1.0), 2) * (1 - 1e-6 * np.arange(P.shape[2]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--reqs", type=int, default=64)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--base", type=int, default=4)
    ap.add_argument("--ks", default="5,6,7,8")
    ap.add_argument("--per-req", default="2.5,3,3.5,4,4.5,5")
    ap.add_argument("--verify-ms", type=float, nargs=2, default=None, metavar=("A", "B"))
    ap.add_argument("--pass-ms", type=float, default=1.3)
    ap.add_argument("--other-ms", type=float, default=0.0)
    a = ap.parse_args(argv)
    A, P = select(load_trace(a.path), a.reqs, a.k)
    print(f"steps {len(A)} x {a.reqs} requests, K {a.k}")
    if not len(A):
        return 1
    half = np.arange(len(A)) % 2 == 0
    C = np.empty_like(P)
    for fit, use in ((half, ~half), (~half, half)):
        for j, f in enumerate(calibrate(A[fit], P[fit])):
            C[use, :, j] = f(P[use][..., j])
    print("P(accept depth j | reached):", [round(float((A[A >= j] > j).mean()), 3) for j in range(a.k)])
    print("mean p1 at reached depth j: ", [round(float(P[..., j][A >= j].mean()), 3) for j in range(a.k)])
    print("calibration over all reached depths (p1 bin: share, P(accept)):")
    m = np.arange(a.k)[None, None, :] <= A[..., None]
    x, y = P[m], (A[..., None] > np.arange(a.k))[m]
    edges = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99, .999, 1.01]
    for lo, hi in zip(edges, edges[1:]):
        b = (x >= lo) & (x < hi)
        if b.any():
            print(f"  [{lo:5.3f}, {hi:5.3f})  {b.mean():6.3f}  {y[b].mean():.3f}")
    for d in (a.base - 1, a.k - 1):  # does the survival score order requests?
        s, t = survival(P)[..., d].ravel(), (A > d).ravel()
        r = np.empty(len(s))
        r[np.argsort(s)] = np.arange(len(s))
        auc = (r[t].mean() - (t.sum() - 1) / 2) / (~t).sum()
        print(f"AUC of cumprod p1 for 'depth {d + 1} accepted': {auc:.3f}")

    def step_ms(rows, passes):
        return a.verify_ms[0] + a.verify_ms[1] * rows + passes * a.pass_ms

    base_tok = 1 + np.minimum(A, a.base).mean()
    base_ms = step_ms(a.reqs * (a.base + 1), a.base) if a.verify_ms else None

    def line(label, tok, rows, passes):
        s = f"{label:30s} tokens/step {tok:.3f} ({tok / base_tok:.3f})  rows {rows:6.1f}"
        if a.verify_ms:
            ms = step_ms(rows, passes)
            est = (base_ms / base_tok + a.other_ms) / (ms / tok + a.other_ms)
            s += f"  step {ms:.2f} ms  est. tok/s x{est:.4f}"
        print(s)

    for d in range(1, a.k + 1):
        line(f"uniform {d}", 1 + np.minimum(A, d).mean(), a.reqs * (d + 1), d)
    for k in (int(v) for v in a.ks.split(",")):
        for per in (float(v) for v in a.per_req.split(",")):
            total = int(round(per * a.reqs))
            if total >= k * a.reqs:
                continue
            for name, pp in (("raw", P), ("cal", C)):
                acc, _ = ranked(A, survival(pp[..., :k]), total)
                line(f"ranked K {k} total {per}R {name}", 1 + acc.mean(), a.reqs + total, k)
            tot = np.minimum(np.minimum(A, k).sum(1), total)  # oracle: budget only on slots that will be accepted
            line(f"oracle K {k} total {per}R", 1 + tot.mean() / a.reqs, a.reqs + total, k)
    return 0


if __name__ == "__main__":
    sys.exit(main())
