"""Kernel lab: the SERVED fused_mlp runtime (src/g4bench/patches/fused_mlp.py) with G4_FUSED_MLP_PP off vs on.

Run on Modal inside the pinned vLLM image:
    g4bench modal script --path kernels/fused_mlp_pp_patch_check.py --execute [-- --m=2048,4096,7234,8704,176]
Loads the runtime module twice (fresh module objects; the env is read once per module): A with the flag unset, B with
G4_FUSED_MLP_PP=1, both with G4_FUSED_MLP=1 and the lead's G4_FUSED_MLP_SMALL=72-192. A interleaves a Gemma 4 12B shaped
gate_up weight in place and runs its load-time check (_after_load); B reuses the interleaved weight, compiles its kernels
(the PP pair too) and runs its own load-time check (which includes the PP tiles). Then for each M: the op's eager
implementation (gate_up_act_impl) under A and B, bit-identity of the outputs (n_diff must be 0 everywhere), the tile
each picks, and CUDA-event timings (hot: iters back-to-back, median over rounds, A/B interleaved). cuBLAS 13.10 is
preloaded as in serving. Writes $G4_OUT_DIR/fused_mlp_pp_patch_check.json.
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
K, I = 3840, 15360
RUNTIME = os.path.join(REPO, "src", "g4bench", "patches", "fused_mlp.py")


def load(name: str, pp: bool):
    os.environ["G4_FUSED_MLP"] = "1"
    os.environ["G4_FUSED_MLP_SMALL"] = "72-192"
    if pp:
        os.environ["G4_FUSED_MLP_PP"] = "1"
    else:
        os.environ.pop("G4_FUSED_MLP_PP", None)
    spec = importlib.util.spec_from_file_location(name, RUNTIME)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _Layer:
    def __init__(self, w):
        self.weight = type("P", (), {"data": w})()


def main() -> int:
    if "--stock" not in sys.argv and not os.environ.get("G4_FMLP_CHILD"):
        sys.path.insert(0, HERE)
        from fused_mlp_bench import reexec_with_cublas
        return reexec_with_cublas(os.path.abspath(__file__))
    import torch

    arg = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in sys.argv[1:] if "=" in a}
    ms = [int(x) for x in arg.get("--m", "2048,4096,7234,8704,176").split(",")]
    rounds, iters = int(arg.get("--rounds", "5")), int(arg.get("--iters", "20"))
    dev = torch.device("cuda")
    res = {"gpu": torch.cuda.get_device_name(), "ld_preload": os.environ.get("LD_PRELOAD", ""), "rows": []}

    a_mod = load("g4fmlp_check_off", pp=False)
    a_mod.pp_enabled(), a_mod.min_m(), a_mod.small_band()   # the gates are read once per module: pin A's now
    b_mod = load("g4fmlp_check_on", pp=True)
    b_mod.pp_enabled(), b_mod.min_m(), b_mod.small_band()
    assert not a_mod.pp_enabled() and b_mod.pp_enabled()
    torch.manual_seed(0)
    w = (torch.randn(2 * I, K, device=dev, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    a_mod._after_load(_Layer(w))                 # interleave in place + compile + load-time check (flag off)
    b_mod._INTERLEAVED.add(w.data_ptr())
    b_mod._CUTE = b_mod._Cute()
    res["check_off"] = {"checked": a_mod._CHECKED, "fns": sorted(a_mod._CUTE.fns)}
    res["check_on"] = b_mod._check(w)            # includes pp_t256x128x64 / pp_t128x256x64_a2x4 at every M >= 768
    res["fns_on"] = sorted(b_mod._CUTE.fns)
    print(json.dumps(res), flush=True)

    ev = lambda: torch.cuda.Event(enable_timing=True)  # noqa: E731
    for m in ms:
        x = torch.randn(m, K, device=dev, dtype=torch.bfloat16)
        oa = a_mod.gate_up_act_impl(x, w)
        ob = b_mod.gate_up_act_impl(x, w)
        torch.cuda.synchronize()
        row = {"M": m, "tile_off": a_mod.tile_for(m) if m >= a_mod.min_m() else ("small" if a_mod.in_small_band(m) else "cublas"),
               "tile_on": b_mod.tile_for(m) if m >= b_mod.min_m() else ("small" if b_mod.in_small_band(m) else "cublas"),
               "n_diff": int((oa.view(torch.int16) != ob.view(torch.int16)).sum()),
               "nan_off": int(torch.isnan(oa).sum()), "nan_on": int(torch.isnan(ob).sum())}
        ta, tb = [], []
        for r in range(rounds):
            for mod, acc in ((a_mod, ta), (b_mod, tb)) if r % 2 == 0 else ((b_mod, tb), (a_mod, ta)):
                s, e = ev(), ev()
                s.record()
                for _ in range(iters):
                    mod.gate_up_act_impl(x, w)
                e.record()
                torch.cuda.synchronize()
                acc.append(s.elapsed_time(e) / iters)
        ha, hb = statistics.median(ta), statistics.median(tb)
        fl = 2 * m * 2 * I * K
        row.update({"off_ms": round(ha, 5), "on_ms": round(hb, 5), "off_tflops": round(fl / ha / 1e9, 1),
                    "on_tflops": round(fl / hb / 1e9, 1), "speedup_on": round(ha / hb, 4)})
        res["rows"].append(row)
        print(json.dumps(row), flush=True)
        with open(os.path.join(OUT, "fused_mlp_pp_patch_check.json"), "w") as f:
            json.dump(res, f, indent=1)
    bad = [r for r in res["rows"] if r["n_diff"] or r["nan_off"] or r["nan_on"]]
    print(json.dumps({"ok": not bad, "bad": bad}), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
