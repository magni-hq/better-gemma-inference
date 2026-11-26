"""Kernel lab: mainloop-tuned fused gate_up + GELU_tanh*mul (kernels/cute_gemm/fused_gemm_pp.py) vs the served kernel
(kernels/cute_gemm/fused_gemm.py) and cuBLAS 13.10, at prefill sizes, on one card in one job.

Run on Modal inside the pinned vLLM image:
    g4bench modal script --path kernels/fused_mlp_pp_bench.py --execute [-- opts]
  --m=2048,4096,7234,8704   M list
  --cfg=a,b                 kernel configs (grammar below); default CONFIGS
  --rounds=5 --iters=30 --cold-iters=8
  --watchdog=S              exit the job after S seconds (hang guard; 0 = off)
  --sass                    also dump each config's SASS opcode mix (CUTE_DSL_KEEP_CUBIN + cuobjdump)
Config grammar: ``{fg|pp}_t{BM}x{BN}x{BK}`` then optional ``_f0|_f1`` (release fence off/on), ``_sb|_ss`` (pp
schedule base/split), ``_u{n}`` (k-tile loop unroll), ``_a{M}x{N}`` (warp atom layout), ``_eg`` / ``_ez`` (timing-only epilogues:
store BF16(gate) / store nothing), ``_al`` (timing-only: every tile writes M-tile 0, no L2 growth), ``_vp`` / ``_va``
(16 B vector stores via an N permutation; pointer / assumed-stride variant), ``_vc`` / ``_ve`` (the same with a
streaming ``st.global.cs`` / L2 evict-first hint), ``_fd`` (branch-free exact division in the vector epilogue), ``_fb`` (the same, whole tile batched),
``_dns`` / ``_dnm`` (timing-only: batched epilogue without stores / without math), ``_to`` (batched-epilogue tail tweaks: row-block order of the last MMAs, paired BF16 rounding, uniform
full-tile stores), ``_c2`` (1x2 cluster, A multicast), ``_o2`` (two CTAs per SM, 4 MMA warps each; use with ``_a2x2``). ``fg`` = served kernel class; ``pp`` defaults = fence off, split schedule.
``served`` (the row the speedups refer to) = fg_t128x128x64 below M = 3072, fg_t128x256x64 from 3072.

Same harness as kernels/fused_mlp_tile_sweep.py: cuBLAS 13.10 side-installed and preloaded (as serving), shapes of
Gemma 4 12B (x [M, 3840], gate_up [30720, 3840] interleaved for the fused kernels). Timing (CUDA events, median over
rounds, kernels interleaved within each round): hot = ``iters`` back-to-back calls; cold = each call alone after a
384 MB scrub write (L2 is 128 MB), median of ``cold-iters``. ``nvidia-smi`` samples the SM clock every 50 ms during
the hot loops (``sm_mhz`` = median over that kernel's windows; ``eff_clk`` = hot TFLOPS / (clock x SMs x 1024)).
Numerics: max abs error vs an fp32 reference and ``n_diff_vs_served`` (elements differing from the served kernel's
output; the k-order of the fp32 accumulation is the same, so 0 = bit-identical). Writes
$G4_OUT_DIR/fused_mlp_pp_bench.json after every M.
"""

from __future__ import annotations

import collections
import contextlib
import datetime
import glob
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("G4_OUT_DIR", ".")
K, I = 3840, 15360
BIG_TILE_M = 3072   # src/g4bench/patches/fused_mlp.py

CONFIGS = [
    "fg_t128x128x64", "fg_t128x256x64",                  # served
    "pp_t128x256x64_f1_sb",                              # pp class, served schedule (control: must equal fg)
    "pp_t128x256x64_f0_sb",                              # fence off only
    "pp_t128x256x64_f1_ss",                              # split schedule only
    "pp_t128x256x64",                                    # fence off + split
    "pp_t128x256x64_u2",
    "pp_t128x256x64_a2x4",
    "pp_t256x128x64",                                    # cuBLAS's tile / warp tile (256x128x64, 64x64 warps)
    "pp_t128x128x64",
    "pp_t128x256x64_eg",                                 # diagnostic: epilogue cost
]

CFG_RE = re.compile(r"^(fg|pp)_t(\d+)x(\d+)x(\d+)((?:_(?:f[01]|sb|ss|u\d+|a\d+x\d+|eg|ez|al|vp|va|vc|ve|fd|fb|o2|dns|dnm|to|c2))*)$")


def parse_cfg(name: str) -> tuple[str, dict]:
    m = CFG_RE.match(name)
    if not m:
        raise ValueError(f"bad config {name!r}")
    mod = m.group(1)
    kw = {"tile_shape_mnk": tuple(int(v) for v in m.group(2, 3, 4))}
    for part in filter(None, m.group(5).split("_")):
        if part in ("f0", "f1"):
            kw["release_fence"] = part == "f1"
        elif part in ("sb", "ss"):
            kw["sched"] = "base" if part == "sb" else "split"
        elif part.startswith("u"):
            kw["k_unroll"] = int(part[1:])
        elif part.startswith("a"):
            a, b = part[1:].split("x")
            kw["atom_layout"] = (int(a), int(b), 1)
        elif part == "eg":
            kw["epilogue"] = "store_gate"
        elif part == "ez":
            kw["epilogue"] = "none"
        elif part == "c2":
            kw["cluster_n"] = 2
        elif part == "to":
            kw["tail_opt"] = True
        elif part in ("dns", "dnm"):
            kw["diag"] = "nostore" if part == "dns" else "nomath"
        elif part == "o2":
            kw["occupancy"] = 2
        elif part == "fd":
            kw["fast_div"] = True
        elif part == "fb":   # fast division, whole-tile batched epilogue
            kw["fast_div"] = True
            kw["batch_epi"] = True
        elif part == "al":
            kw["epilogue"] = "alias"
        elif part in ("vp", "va", "vc", "ve"):
            kw["vec_store"] = {"vp": "ptr", "va": "assume", "vc": "cs", "ve": "ef"}[part]
    if mod == "fg" and set(kw) - {"tile_shape_mnk", "atom_layout", "epilogue"}:
        raise ValueError(f"{name}: fg takes only tile / atom / eg")
    return mod, kw


def smi_start(period_ms=50):
    return subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,clocks.sm,power.draw", "--format=csv,noheader,nounits",
                             f"-lms={period_ms}"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)


def smi_stop(p) -> list[tuple[float, float, float]]:
    p.terminate()
    try:
        out = p.communicate(timeout=5)[0]
    except subprocess.TimeoutExpired:
        p.kill()
        out = p.communicate()[0]
    rows = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        try:
            ts = datetime.datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            rows.append((ts, float(parts[1]), float(parts[2])))
        except (ValueError, IndexError):
            continue
    return rows


def sass_mix(dump_dir: str) -> dict:
    """Opcode counts of every cubin CuTe DSL kept (CUTE_DSL_KEEP_CUBIN)."""
    res = {"files": {}}
    tool = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    res["tool"] = tool if os.path.exists(tool) else None
    if not shutil.which("nvdisasm"):
        for pkg in ("nvidia-cuda-nvdisasm", "nvidia-cuda-nvdisasm-cu12"):
            subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--quiet", "--target", "/tmp/nvd", pkg],
                           capture_output=True, text=True, timeout=300)
            found = glob.glob("/tmp/nvd/**/nvdisasm", recursive=True)
            if found:
                os.chmod(found[0], 0o755)
                os.environ["PATH"] = os.path.dirname(found[0]) + ":" + os.environ["PATH"]
                os.environ["NVDISASM_PATH"] = os.path.dirname(found[0])
                res["nvdisasm"] = found[0]
                break
    cubins = sorted(glob.glob(os.path.join(dump_dir, "**", "*.cubin"), recursive=True))
    res["n_cubins"] = len(cubins)
    res["listing"] = sorted(os.path.basename(p) for p in glob.glob(os.path.join(dump_dir, "**", "*"), recursive=True))[:60]
    if not res["tool"]:
        return res
    for cb in cubins:
        r = subprocess.run([tool, "-sass", cb], capture_output=True, text=True, timeout=120)
        if r.returncode and shutil.which("nvdisasm"):
            r = subprocess.run(["nvdisasm", "-hex", cb], capture_output=True, text=True, timeout=120)
        tag = os.path.basename(os.path.dirname(cb))
        with open(os.path.join(OUT, f"sass_{tag}.txt"), "w") as fh:
            fh.write(r.stdout)
        ops = collections.Counter(mm.group(1) for mm in re.finditer(
            r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P[T0-9]+\s+)?([A-Z][A-Z0-9_]*)((?:\.[A-Z0-9_]+)*)", r.stdout))
        full = collections.Counter(mm.group(1) + mm.group(2) for mm in re.finditer(
            r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P[T0-9]+\s+)?([A-Z][A-Z0-9_]*)((?:\.[A-Z0-9_]+)*)", r.stdout)
            if mm.group(1) in ("HMMA", "LDSM", "SYNCS", "FENCE", "LDL", "STL", "BAR", "STG", "MUFU", "UTMALDG"))
        res["files"][tag] = {"chars": len(r.stdout), "rc": r.returncode, "ops": ops.most_common(45), "detail": full.most_common(30),
                                              "err": r.stderr[-200:]}
    return res


def main() -> int:
    if "--stock" not in sys.argv and not os.environ.get("G4_FMLP_CHILD"):
        sys.path.insert(0, HERE)
        from fused_mlp_bench import reexec_with_cublas
        return reexec_with_cublas(os.path.abspath(__file__))
    arg = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in sys.argv[1:] if "=" in a}
    want_sass = "--sass" in sys.argv
    wd = float(arg.get("--watchdog", "0"))
    if wd > 0:   # a hung kernel (e.g. a pipeline deadlock) ends the job instead of running to the Modal timeout
        import threading

        def _bark():
            print(json.dumps({"watchdog": wd, "msg": "timeout, exiting"}), flush=True)
            os._exit(3)
        threading.Timer(wd, _bark).start()
    dump_dir = tempfile.mkdtemp(prefix="cute_dump_")
    if want_sass:
        os.environ.update({"CUTE_DSL_KEEP_CUBIN": "1", "CUTE_DSL_KEEP_PTX": "1", "CUTE_DSL_DUMP_DIR": dump_dir})
    import torch
    import torch.nn.functional as F

    ms = [int(x) for x in arg.get("--m", "2048,4096,7234,8704").split(",")]
    cfgs = [c for c in arg.get("--cfg", ",".join(CONFIGS)).split(",") if c]
    for need in ("fg_t128x128x64", "fg_t128x256x64"):
        if need not in cfgs:
            cfgs.insert(0, need)
    rounds = int(arg.get("--rounds", "5"))
    iters = int(arg.get("--iters", "30"))
    cold_iters = int(arg.get("--cold-iters", "8"))

    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    info = {"gpu": props.name, "sms": props.multi_processor_count, "torch": torch.__version__,
            "ld_preload": os.environ.get("LD_PRELOAD", ""), "configs": cfgs}
    torch.ones(1, device=dev) @ torch.ones(1, 1, device=dev)
    torch.backends.cuda.matmul.allow_tf32 = False

    sys.path.insert(0, os.path.join(HERE, "cute_gemm"))
    import cutlass
    import cutlass.cute as cute
    import cutlass.torch as cutlass_torch
    from cutlass.cute.runtime import from_dlpack
    import fused_gemm as FG
    import fused_gemm_pp as PP
    info["cutlass"] = getattr(cutlass, "__version__", None)
    print(json.dumps(info), flush=True)
    cstream = cutlass_torch.current_stream()
    max_active = cutlass.utils.HardwareInfo().get_max_active_clusters(1)
    try:
        info["max_active_clusters_2"] = cutlass.utils.HardwareInfo().get_max_active_clusters(2)
    except Exception as e:  # noqa: BLE001
        info["max_active_clusters_2"] = repr(e)[:200]
    print(json.dumps({"max_active_1": max_active, "max_active_2": info["max_active_clusters_2"]}), flush=True)

    def ct(t, rows, cols):
        return from_dlpack(t.as_strided((rows, cols, 1), (t.stride(0), 1, rows * t.stride(0))),
                           assumed_align=16).mark_layout_dynamic(leading_dim=1)

    torch.manual_seed(0)
    w = (torch.randn(2 * I, K, device=dev, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    w_il = FG.interleave(w)
    gelu_mul = torch.compile(lambda y: F.gelu(y[:, :I], approximate="tanh") * y[:, I:], dynamic=False)
    scrub = torch.empty(384 * 1024**2 // 4, device=dev, dtype=torch.float32)

    xs = torch.randn(512, K, device=dev, dtype=torch.bfloat16)
    os_ = torch.empty(512, I, device=dev, dtype=torch.bfloat16)
    fns: dict = {}
    compiles = []
    for name in cfgs:
        t0 = time.time()
        buf = io.StringIO()
        try:
            mod, kw = parse_cfg(name)
            cls = FG.Sm120FusedMlpKernel if mod == "fg" else PP.Sm120FusedMlpPPKernel
            kern = cls(cutlass.Float32, **kw)
            with contextlib.redirect_stdout(buf):
                fns[name] = cute.compile(kern, ct(xs, 512, K), ct(w_il, 2 * I, K), ct(os_, 512, I), max_active, cstream)
            compiles.append({"cfg": name, "s": round(time.time() - t0, 1), "printed": buf.getvalue().strip()[-80:]})
        except (Exception, SystemExit) as e:  # noqa: BLE001
            compiles.append({"cfg": name, "error": (type(e).__name__ + ": " + str(e))[-1500:]})
        if want_sass:   # keep this config's cubin apart (the dump file name only depends on the class)
            sub = os.path.join(dump_dir, "cfg_" + name)
            os.makedirs(sub, exist_ok=True)
            for f_ in glob.glob(os.path.join(dump_dir, "*.cubin")):
                shutil.move(f_, os.path.join(sub, os.path.basename(f_)))
        print(json.dumps(compiles[-1]), flush=True)
    del xs, os_
    if want_sass:
        try:
            info["sass"] = sass_mix(dump_dir)
            info["sass"]["cwd_cubins"] = glob.glob("*.cubin")[:10] + glob.glob("/tmp/**/*.cubin", recursive=True)[:10]
        except Exception as e:  # noqa: BLE001
            info["sass"] = {"error": repr(e)[:400]}
        print(json.dumps({"sass": info["sass"]})[:20000], flush=True)

    ev = lambda: torch.cuda.Event(enable_timing=True)  # noqa: E731
    windows: dict = collections.defaultdict(list)

    def hot(name, fn):
        s, e = ev(), ev()
        t0 = time.time()
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        windows[name].append((t0, time.time()))
        return s.elapsed_time(e) / iters

    def cold(fn):
        ts = []
        for _ in range(cold_iters):
            scrub.fill_(1.0)
            s, e = ev(), ev()
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        return statistics.median(ts)

    rows = []
    for m in ms:
        x = torch.randn(m, K, device=dev, dtype=torch.bfloat16)
        ref = x.float() @ w.float().t()
        ref = F.gelu(ref[:, :I], approximate="tanh") * ref[:, I:]
        y = torch.empty(m, 2 * I, device=dev, dtype=torch.bfloat16)
        base_out = gelu_mul(F.linear(x, w))
        cur = "fg_t128x256x64" if m >= BIG_TILE_M else "fg_t128x128x64"
        kfns = {"cublas+gelu": lambda: gelu_mul(torch.mm(x, w.t(), out=y)),
                "cublas_gemm": lambda: torch.mm(x, w.t(), out=y)}
        d0 = (base_out.float() - ref).abs()
        num = {"cublas+gelu": {"max_abs_err": d0.max().item(), "mean_abs_err": d0.mean().item()}}
        ca, cb = ct(x, m, K), ct(w_il, 2 * I, K)
        outs = {}
        for name, fn in fns.items():
            out = torch.full((m, I), float("nan"), device=dev, dtype=torch.bfloat16)
            co = ct(out, m, I)
            try:
                print(json.dumps({"M": m, "first_call": name}), flush=True)
                fn(ca, cb, co, cstream)
                torch.cuda.synchronize()
                if any(t in name.split("_") for t in ("eg", "ez", "al", "dns", "dnm")):
                    num[name] = {"diagnostic": "stores BF16(gate)"}
                else:
                    if not torch.isfinite(out).all():
                        raise RuntimeError(f"non-finite: {int((~torch.isfinite(out)).sum())}")
                    d = (out.float() - ref).abs()
                    num[name] = {"max_abs_err": d.max().item(), "mean_abs_err": d.mean().item()}
                    outs[name] = out
                kfns[name] = (lambda fn=fn, co=co: fn(ca, cb, co, cstream))
            except Exception as e:  # noqa: BLE001
                num[name] = {"error": repr(e)[:400]}
        if cur in outs:
            for name, out in outs.items():
                num[name]["n_diff_vs_served"] = int((out != outs[cur]).sum())
        del outs
        for fn in kfns.values():   # warm
            fn()
        torch.cuda.synchronize()
        windows.clear()
        th: dict = {k: [] for k in kfns}
        tc: dict = {k: [] for k in kfns}
        smi = smi_start()
        time.sleep(0.2)
        for r in range(rounds):
            order = list(kfns.items())
            if r % 2:
                order.reverse()
            for k_, fn in order:
                th[k_].append(hot(k_, fn))
        samples = smi_stop(smi)
        for r in range(max(1, rounds // 2)):
            for k_, fn in kfns.items():
                tc[k_].append(cold(fn))
        fl = 2 * m * 2 * I * K
        base_h = statistics.median(th["cublas+gelu"])
        cur_h = statistics.median(th.get(cur, [float("nan")]))
        cur_c = statistics.median(tc.get(cur, [float("nan")]))
        for k_ in kfns:
            h, c = statistics.median(th[k_]), statistics.median(tc[k_])
            clk = [s_[1] for s_ in samples for (a, b) in windows[k_] if a + 0.02 <= s_[0] <= b]
            mhz = statistics.median(clk) if clk else None
            r_ = {"M": m, "kernel": k_, "hot_ms": round(h, 5), "cold_ms": round(c, 5),
                  "hot_tflops": round(fl / h / 1e9, 1), "cold_tflops": round(fl / c / 1e9, 1),
                  "hot_spread": round((max(th[k_]) - min(th[k_])) / h, 4),
                  "speedup_vs_served_hot": round(cur_h / h, 4), "speedup_vs_served_cold": round(cur_c / c, 4),
                  "speedup_vs_cublas_gelu": round(base_h / h, 4), "sm_mhz": mhz, "n_clk": len(clk)}
            if mhz:
                r_["eff_clk"] = round(fl / h / 1e9 * 1e12 / (mhz * 1e6 * props.multi_processor_count * 1024), 4)
            r_.update(num.get(k_, {}))
            rows.append(r_)
            print(json.dumps(r_), flush=True)
        with open(os.path.join(OUT, "fused_mlp_pp_bench.json"), "w") as f:
            json.dump({"info": info, "compiles": compiles, "rows": rows}, f, indent=1)
        del x, ref, y, base_out
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
