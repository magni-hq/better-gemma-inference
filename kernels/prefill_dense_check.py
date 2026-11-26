"""Kernel lab: the SERVED runtimes with the prefill tile flags off vs on - correctness and per-forward linear time.

Run on Modal inside the pinned vLLM image:
    g4bench modal script --path kernels/prefill_dense_check.py --execute [-- --m=... --rounds=5 --iters=20]

A = src/g4bench/patches/fused_mlp.py with the lead's flags (G4_FUSED_MLP=1, G4_FUSED_MLP_SMALL=72-192,
G4_FUSED_MLP_PP=1); B = the same plus G4_FUSED_MLP_MT=1 and G4_PREFILL_DENSE=1 (fresh module objects; each reads
its env once). gate_up: A's and B's ``gate_up_act_impl`` on one interleaved Gemma 4 12B shaped weight (B also runs
its load-time check, which includes the MT tiles). qkv / o / down: B's prefill_dense runtime attaches to stand-in
layers (``maybe_attach``: compiles, runs the load-time check against F.linear on the real weight) and its
``linear_impl`` is compared with ``F.linear`` (= the served path, cuBLAS 13.10 preloaded as in serving): elements
differing (``n_diff``; 0 = bit-identical), max abs difference, NaNs, the tile picked, and CUDA-event timings (iters
back-to-back over rotated weight copies, median over rounds, A/B interleaved). Per M: linear time per forward
(40 sliding + 8 global layers) A vs B. Writes $G4_OUT_DIR/prefill_dense_check.json; exit 1 on any NaN or, for
gate_up, any difference.
"""

from __future__ import annotations

import importlib.util
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.environ.get("G4_OUT_DIR", ".")
H, I = 3840, 15360
RUNTIME = os.path.join(REPO, "src", "g4bench", "patches", "fused_mlp.py")
SHAPES = {"qkv_s": (8192, 3840, 40), "qkv_g": (8704, 3840, 8), "o_s": (3840, 4096, 40), "o_g": (3840, 8192, 8),
          "down": (3840, 15360, 48)}
DEFAULT_M = ("819,858,900,940,980,1024,1100,1300,1500,1640,1712,1800,1900,2048,2300,2600,3000,3500,4096,5000,6000,"
             "6553,7234,7800,8192,8704,777,600")


def load(name: str, on: bool):
    os.environ.update({"G4_FUSED_MLP": "1", "G4_FUSED_MLP_SMALL": "72-192", "G4_FUSED_MLP_PP": "1"})
    for k in ("G4_FUSED_MLP_MT", "G4_PREFILL_DENSE"):
        if on:
            os.environ[k] = "1"
        else:
            os.environ.pop(k, None)
    spec = importlib.util.spec_from_file_location(name, RUNTIME)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    mod.pp_enabled(), mod.min_m(), mod.small_band(), mod.mt_enabled(), mod.dense_enabled()   # pin the gates now
    return mod


class _Layer:
    def __init__(self, w, prefix=""):
        self.weight = type("P", (), {"data": w})() if prefix == "" else w
        self.prefix = prefix
        self.bias = None


def default_unquantized_gemm(layer, x, weight, bias=None):   # stand-in for vLLM's (same name: attach checks it)
    import torch.nn.functional as F
    return F.linear(x, weight, bias)


class _Method:
    def __init__(self):
        self._gemm_impl = default_unquantized_gemm


def main() -> int:
    if "--stock" not in sys.argv and not os.environ.get("G4_FMLP_CHILD"):
        sys.path.insert(0, HERE)
        from fused_mlp_bench import reexec_with_cublas
        return reexec_with_cublas(os.path.abspath(__file__))
    import torch
    import torch.nn.functional as F

    arg = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in sys.argv[1:] if "=" in a}
    ms = [int(x) for x in arg.get("--m", DEFAULT_M).split(",") if x]
    rounds, iters = int(arg.get("--rounds", "5")), int(arg.get("--iters", "20"))
    dev = torch.device("cuda")
    res = {"gpu": torch.cuda.get_device_name(), "ld_preload": os.environ.get("LD_PRELOAD", ""), "rows": [],
           "summary": []}

    a_mod = load("g4fmlp_dense_off", on=False)
    b_mod = load("g4fmlp_dense_on", on=True)
    assert not a_mod.mt_enabled() and b_mod.mt_enabled() and b_mod.dense_enabled() and not a_mod.dense_enabled()
    torch.manual_seed(0)
    wg = (torch.randn(2 * I, H, device=dev, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    a_mod._after_load(_Layer(wg))                 # interleave in place + compile + load-time check (flags off)
    b_mod._INTERLEAVED.add(wg.data_ptr())
    b_mod._CUTE = b_mod._Cute()
    res["check_gate_up_on"] = b_mod._check(wg)
    res["mt_table"] = [list(r) for r in b_mod.MT_TABLE]
    dn = b_mod._dense()
    weights, checks = {}, {}
    for s, (n, k, _) in SHAPES.items():
        w0 = (torch.randn(n, k, device=dev, dtype=torch.float32) * (1.0 / k ** 0.5)).to(torch.bfloat16)
        lay = _Layer(w0, prefix=f"language_model.model.layers.0.self_attn.{s}")
        meth = _Method()
        ok = dn.maybe_attach(meth, lay)
        checks[s] = {"attached": ok, "check": dn._CHECKED.get((n, k))}
        reps = max(1, min(8, -(-256 * 2**20 // (n * k * 2))))
        weights[s] = [w0] + [w0.clone() for _ in range(reps - 1)]
    res["dense_checks"] = checks
    res["dense_table"] = {f"{n}x{k}": v for (n, k), v in dn.TILE_TABLE.items()}
    print(json.dumps({k: res[k] for k in ("check_gate_up_on", "mt_table", "dense_checks", "dense_table")}), flush=True)

    ev = lambda: torch.cuda.Event(enable_timing=True)  # noqa: E731

    def timed(fa, fb, nw):
        ta, tb = [], []
        for r in range(rounds):
            for f, acc in ((fa, ta), (fb, tb)) if r % 2 == 0 else ((fb, tb), (fa, ta)):
                s_, e_ = ev(), ev()
                s_.record()
                for it in range(iters):
                    f(it % nw)
                e_.record()
                torch.cuda.synchronize()
                acc.append(s_.elapsed_time(e_) / iters)
        return statistics.median(ta), statistics.median(tb)

    bad = []
    for m in ms:
        tot_a = tot_b = 0.0
        # gate_up (count 48)
        x = torch.randn(m, H, device=dev, dtype=torch.bfloat16)
        oa, ob = a_mod.gate_up_act_impl(x, wg), b_mod.gate_up_act_impl(x, wg)
        torch.cuda.synchronize()
        row = {"M": m, "shape": "gate_up",
               "tile_off": a_mod.tile_for(m) if m >= a_mod.min_m() else "small",
               "tile_on": b_mod.tile_for(m) if m >= b_mod.min_m() else "small",
               "n_diff": int((oa.view(torch.int16) != ob.view(torch.int16)).sum()),
               "nan": int(torch.isnan(oa).sum()) + int(torch.isnan(ob).sum())}
        ha, hb = timed(lambda j: a_mod.gate_up_act_impl(x, wg), lambda j: b_mod.gate_up_act_impl(x, wg), 1)
        row.update({"off_ms": round(ha, 5), "on_ms": round(hb, 5), "speedup_on": round(ha / hb, 4)})
        tot_a += 48 * ha
        tot_b += 48 * hb
        if row["n_diff"] or row["nan"]:
            bad.append(row)
        res["rows"].append(row)
        print(json.dumps(row), flush=True)
        del x, oa, ob
        for s, (n, k, cnt) in SHAPES.items():
            wl = weights[s]
            x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
            ra, rb = F.linear(x, wl[0]), dn.linear_impl(x, wl[0])
            rb2 = dn.linear_impl(x, wl[0])
            torch.cuda.synchronize()
            row = {"M": m, "shape": s, "tile_on": dn.choose(n, k, m) or "cublas",
                   "n_diff": int((ra.view(torch.int16) != rb.view(torch.int16)).sum()),
                   "max_abs": float((ra.float() - rb.float()).abs().max()),
                   "rerun_n_diff": int((rb.view(torch.int16) != rb2.view(torch.int16)).sum()),
                   "nan": int(torch.isnan(rb).sum())}
            ha, hb = timed(lambda j: F.linear(x, wl[j]), lambda j: dn.linear_impl(x, wl[j]), len(wl))
            row.update({"off_ms": round(ha, 5), "on_ms": round(hb, 5), "speedup_on": round(ha / hb, 4)})
            tot_a += cnt * ha
            tot_b += cnt * hb
            if row["nan"] or row["rerun_n_diff"]:
                bad.append(row)
            res["rows"].append(row)
            print(json.dumps(row), flush=True)
            del x, ra, rb, rb2
        sm = {"M": m, "per_forward_off_ms": round(tot_a, 3), "per_forward_on_ms": round(tot_b, 3),
              "saved_ms": round(tot_a - tot_b, 3), "speedup": round(tot_a / tot_b, 4)}
        res["summary"].append(sm)
        print(json.dumps(sm), flush=True)
        with open(os.path.join(OUT, "prefill_dense_check.json"), "w") as f:
            json.dump(res, f, indent=1)
    nd = [r for r in res["rows"] if r["shape"] != "gate_up" and r["n_diff"]]
    print(json.dumps({"ok": not bad, "bad": bad, "dense_rows_not_bit_identical": len(nd),
                      "dense_max_abs": max([r["max_abs"] for r in nd], default=0.0)}), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
