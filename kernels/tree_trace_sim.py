"""Equal vs batch-global tree node budgets from tree_trace logs (D-152; pure numpy).

    python kernels/tree_trace_sim.py <run dir | server.log> [...]

Per file: tokens per request-step actually accepted under the run's own policy (on-policy, the number that counts),
and the same steps re-scored for equal / global budgets at the trace's own state (off-policy for the other policy).
"""

import importlib.util
import pathlib
import sys

import numpy as np


def mod():
    p = pathlib.Path(__file__).resolve().parents[1] / "src/g4bench/patches/tree_trace.py"
    spec = importlib.util.spec_from_file_location("tree_trace", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def counts_global(scores, base, cap):
    s = np.where(np.arange(scores.shape[1])[None] < cap[:, None], scores, -np.inf)
    win = np.argsort(-s, axis=None, kind="stable")[:int(base.sum())]
    return np.bincount(win // s.shape[1], minlength=len(s))


def accept(step, counts):
    k = np.arange(step["ranks"].shape[1])[None]
    ok = (step["ranks"] < counts[:, None]) & (k < step["a_full"][:, None])
    return np.cumprod(ok, 1).sum(1)


def main(paths) -> int:
    T = mod()
    for path in paths:
        p = pathlib.Path(path)
        for f in [p] if p.is_file() else sorted(p.rglob("server.log")):
            with f.open(encoding="utf-8", errors="replace") as fh:
                steps = list(T.read(fh))
            print(f"== {f}: {len(steps)} tree steps")
            by = {}
            for s in steps:
                by.setdefault(len(s["n"]), []).append(s)
            for R, ss in sorted(by.items()):
                pol = np.concatenate([s["a_pol"] for s in ss])
                full = np.concatenate([s["a_full"] for s in ss])
                line = f"  {R} tree requests: {len(ss):5d} steps  on-policy tokens/step {1 + pol.mean():.4f}"
                for off in (32,):
                    eq = np.concatenate([accept(s, s["n"] - off) for s in ss])
                    gc = [counts_global(s["scores"], s["n"] - off, s["n"]) for s in ss]
                    gl = np.concatenate([accept(s, c) for s, c in zip(ss, gc)])
                    allc = np.concatenate(gc)
                    line += (f"  re-scored equal {1 + eq.mean():.4f}  global {1 + gl.mean():.4f} "
                             f"({(1 + gl.mean()) / (1 + eq.mean()):.4f})  all nodes {1 + full.mean():.4f}; global "
                             f"nodes per request p10/p50/p90/max {np.percentile(allc, [10, 50, 90]).tolist()} "
                             f"{allc.max()}, at the cap {np.mean(allc >= 56):.3f}")
                print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
