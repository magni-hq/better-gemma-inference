"""Kernel lab: draft-head v2 (fused top-k merge, scan configs, vocabulary subsets) vs the serving v1 path.

The kernels timed are the patch runtime's own (src/g4bench/patches/mtp_draft_head_q.py, imported as a module, so the
bench and serving run identical code):
  old    v1 INT4 scan -> torch.topk(k) over [M, ncand] -> _g4_dhq_rescore            (what serves today)
  fused  v2 INT4 scan -> _g4_dhq_merge_rescore (exact top-k merge + BF16 rescore)    (G4_DRAFT_HEAD_FUSED=1)
  scan   scan launch alone (old = v1 kernel; fused = v2 kernel with the given config) -> bandwidth vs the floor
for batch rows M in --ms, full vocabulary and vocabulary subsets of --subsets rows, and every --configs entry
(G4_DRAFT_HEAD_SCAN syntax; ";"-separated). Weights: the real draft head from the HF cache (same loader as
kernels/draft_head_scan.py), synthetic on failure or with --synthetic. Timing: CUDA graphs, one graph per weight
copy replayed round-robin over a ring of copies >= 3x the L2 (cold weights, as in serving).

Agreement (eval rows in chunks of 64): fused vs old token (must be identical on the full vocabulary: same scan math,
same candidate set), each vs the exact BF16 argmax (full vocab), and on subsets vs the subset's exact BF16 argmax.
Synthetic activations ("realistic" = unit-RMS embedding row of a random token + noise, as kernels/draft_head_scan.py;
the subset always contains those tokens, padded with random ids, so the full-vocab agreement on subsets is only
indicative: real drafts follow the text's token distribution, which kernels/draft_vocab_from_texts.py targets).

Run on Modal inside the pinned vLLM image:
    g4bench modal script --path kernels/draft_head_scan_v2_bench.py --execute [-- --ms 1,4,16,32,64]
Writes $G4_OUT_DIR/draft_head_scan_v2.json and prints one JSON line per result.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from g4bench.patches import mtp_draft_head_q as P  # noqa: E402

_spec = importlib.util.spec_from_file_location("g4_draft_head_scan", HERE / "draft_head_scan.py")
DHS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(DHS)

triton = P.triton
SUP = DHS.SUP
COLD_BYTES = 384 * 1024 ** 2
FLOOR_TBS = 1.46        # serving-measured copy bandwidth on the RTX PRO 6000 (D-104); the run also measures its own
DEFAULT_CONFIGS = ("tiles=1;tiles=2;tiles=4;tiled=1;tiles=2,tiled=1;tiles=4,tiled=1;warps=8,stages=3;"
                   "radix=1;radix=4;mwarps=4;mwarps=16")


def emit(rows: list, row: dict) -> None:
    rows.append(row)
    print(json.dumps(row), flush=True)


def parse_cfg(s: str) -> dict:
    return P.requested_scan_cfg({P.ENV_SCAN: s})


def cfg_name(cfg: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in cfg.items() if v != P.SCAN_DEFAULTS[k]) or "default"


def ring(dhq, n: int) -> list:
    """dhq plus n-1 shallow copies with their own quantized tensors (same config, other addresses)."""
    out = [dhq]
    for _ in range(n - 1):
        c = copy.copy(dhq)
        c.w = {k: v.clone() for k, v in dhq.w.items()}
        out.append(c)
    return out


def with_cfg(objs: list, cfg: dict, fused: bool) -> list:
    out = []
    for o in objs:
        c = copy.copy(o)
        c.cfg, c.fused = dict(cfg), fused
        c.v2 = True
        out.append(c)
    return out


def scan_only(d, h):
    """The scan launch of d's pipeline alone (v1 kernel for a v1 object, v2 kernel otherwise)."""
    M = h.shape[0]
    bm = P.block_m(M)
    ov = torch.empty((M, d.ncand), device=h.device, dtype=torch.float32)
    oi = torch.empty((M, d.ncand), device=h.device, dtype=torch.int32)
    if not d.v2:
        P._g4_dhq_int4_scan[(d.nblk, triton.cdiv(M, bm))](
            h, d.w["q"], d.w["s"], ov, oi, M, d.V, d.ncand, K=d.D, SUP0=d.sup[0], SUP1=d.sup[1], TOPT_=P.TOPT,
            GROUP_=P.GROUP, HALF=P.GROUP // 2, BLOCK_M=bm, BLOCK_N_=P.BLOCK_N, num_warps=P.SCAN_WARPS,
            num_stages=P.SCAN_STAGES)
        return ov, oi
    cfg = d.cfg
    P._g4_dhq_int4_scan_v2[(d.nblk // cfg["tiles"], triton.cdiv(M, bm))](
        h, d.w["q"], d.w["s"], d.ids if d.ids is not None else oi, ov, oi, M, d.n_rows, d.n_pad, d.ncand, K=d.D,
        SUP0=d.sup[0], SUP1=d.sup[1], TOPT_=P.TOPT, GROUP_=P.GROUP, HALF=P.GROUP // 2, BLOCK_M=bm,
        BLOCK_N_=P.BLOCK_N, TILES=cfg["tiles"], TILED=d.tiled, HAS_IDS=d.ids is not None, num_warps=cfg["warps"],
        num_stages=cfg["stages"])
    return ov, oi


def tokens(d, H) -> torch.Tensor:
    return torch.cat([d.top_tokens(H[i:i + 64]) for i in range(0, H.shape[0], 64)])


def exact_ref(W, H, allowed=None) -> torch.Tensor:
    return torch.cat([P.reference_argmax(H[i:i + 256], W, SUP, allowed) for i in range(0, H.shape[0], 256)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="1,4,16,32,64")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--subsets", default="32768,65536", help="subset sizes (rows); empty = full vocab only")
    ap.add_argument("--configs", default=DEFAULT_CONFIGS, help="';'-separated G4_DRAFT_HEAD_SCAN strings")
    ap.add_argument("--subset-configs", default="tiles=1;tiles=2,tiled=1", help="configs timed on subsets")
    ap.add_argument("--eval-rows", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--budget-s", type=float, default=480.0, help="skip remaining timings past this wall time")
    args = ap.parse_args()
    t_start = time.time()
    ms = [int(x) for x in args.ms.split(",") if x]
    subsets = [int(x) for x in args.subsets.split(",") if x]
    configs = [parse_cfg(s) for s in args.configs.split(";")]
    sub_configs = [parse_cfg(s) for s in args.subset_configs.split(";")]
    out_dir = os.environ.get("G4_OUT_DIR", ".")
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    info = {"gpu": props.name, "sm": f"{props.major}.{props.minor}", "sms": props.multi_processor_count,
            "torch": torch.__version__, "triton": getattr(triton, "__version__", None), "args": vars(args)}
    rows: list = []
    if triton is None:
        info["error"] = "triton not importable"
        print(json.dumps(info))
        return 1
    buf = torch.empty(512 * 1024 ** 2, device=dev, dtype=torch.uint8)
    dst = torch.empty_like(buf)
    info["copy_bandwidth_gbs"] = round(2 * buf.numel() / DHS.bench(lambda: dst.copy_(buf), 20) / 1e6, 1)
    del buf, dst

    W, synthetic = None, args.synthetic
    if not synthetic:
        try:
            W, meta = DHS.load_head(dev)
            info["weights"] = meta
        except Exception as e:  # noqa: BLE001
            info["weights_error"] = repr(e)[:500]
            synthetic = True
    if synthetic:
        W = (torch.randn(DHS.V, DHS.D, device=dev) * 0.03).to(torch.bfloat16)
    info["synthetic"] = synthetic
    V, D = W.shape
    print(json.dumps(info), flush=True)

    # Activation sets (as kernels/draft_head_scan.py).
    R = args.eval_rows
    g = torch.Generator(device=dev).manual_seed(1)
    H_rand = torch.randn(R, D, device=dev, generator=g).to(torch.bfloat16)
    tok = torch.randint(0, V - 2048, (R,), device=dev, generator=g)
    e = W[tok].float()
    e = e / e.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-12)
    a = 0.15 + 0.45 * torch.rand(R, 1, device=dev, generator=g)
    H_real = (a * e + (1 - a * a).sqrt() * torch.randn(R, D, device=dev, generator=g)).to(torch.bfloat16)
    sets = {"random": H_rand.contiguous(), "realistic": H_real.contiguous()}
    del e
    refs = {name: exact_ref(W, H) for name, H in sets.items()}

    # BF16 baseline timing (what upstream vLLM does), for scale.
    sup_t = torch.tensor(SUP, device=dev, dtype=torch.long)
    base_us = {}
    for m in ms:
        h = H_real[:m].contiguous()
        try:
            base_us[m] = round(1e3 * DHS.graph_ring([lambda: DHS.baseline(h, W, sup_t)], args.iters), 2)
        except Exception as ex:  # noqa: BLE001
            base_us[m] = None
            emit(rows, {"kind": "error", "stage": f"baseline M={m}", "error": repr(ex)[:300]})
    emit(rows, {"kind": "baseline_bf16", "us": base_us})

    def cold_n(d) -> int:
        return max(1, math.ceil(COLD_BYTES / d.nbytes()))

    def time_us(objs, fn, h) -> float:
        fns = [lambda o=o: fn(o, h) for o in objs]
        return round(1e3 * DHS.graph_ring(fns, args.iters), 2)

    # Variants: (label, subset size or None, subset ids)
    variants = [("full", None, None)]
    for n in subsets:
        gs = torch.Generator().manual_seed(n)
        must = torch.unique(tok.cpu())
        fill = torch.randperm(V, generator=gs)
        fill = fill[~torch.isin(fill, torch.tensor(SUP))]
        cand = torch.cat([must, fill[~torch.isin(fill, must)]])
        ids = torch.sort(cand[:n]).values
        variants.append((f"subset{n}", n, ids))

    summary = {"kind": "summary", "k": args.k, "synthetic": synthetic, "floor_us_at_1.46TBs": None, "best": {}}
    for label, n, ids in variants:
        t0 = time.time()
        old = P.DraftHeadQ(W, "int4", k=args.k, suppress=SUP, subset=ids)          # subset -> v2 scan + topk
        tiled_base = None
        bytes_scan = old.nbytes()
        floor_us = round(bytes_scan / (FLOOR_TBS * 1e12) * 1e6, 1)
        if n is None:
            summary["floor_us_at_1.46TBs"] = floor_us
        emit(rows, {"kind": "variant", "variant": label, "rows_scanned": old.n_pad, "ncand": old.ncand,
                    "k": old.k, "scan_bytes": bytes_scan, "floor_us_at_1.46TBs": floor_us,
                    "build_s": round(time.time() - t0, 1)})
        allowed = None
        if ids is not None:
            allowed = torch.zeros(V, dtype=torch.bool, device=dev)
            allowed[old.ids[:old.n_rows].long()] = True
        old_toks = {name: tokens(old, H) for name, H in sets.items()}
        sub_refs = {name: exact_ref(W, H, allowed) for name, H in sets.items()} if ids is not None else refs
        emit(rows, {"kind": "agreement", "variant": label, "path": "old", **{
            f"{name}_vs_exact_full": round(float((old_toks[name] == refs[name]).float().mean()), 5)
            for name in sets}, **({f"{name}_vs_exact_subset": round(float((old_toks[name] == sub_refs[name])
                                                                            .float().mean()), 5) for name in sets}
                                   if ids is not None else {})})
        old_ring = ring(old, cold_n(old))
        row_ring = None
        tiled_ring = None
        cfgs = configs if n is None else sub_configs
        best = {}
        for cfg in cfgs:
            name = cfg_name(cfg)
            try:
                if cfg["tiled"]:
                    if tiled_base is None:
                        tiled_base = P.DraftHeadQ(W, "int4", k=args.k, suppress=SUP, subset=ids, fused=True,
                                                  scan_cfg=cfg)
                        tiled_ring = ring(tiled_base, cold_n(tiled_base))
                    base_objs = tiled_ring
                else:
                    if row_ring is None:
                        rb = P.DraftHeadQ(W, "int4", k=args.k, suppress=SUP, subset=ids, fused=True)
                        row_ring = ring(rb, cold_n(rb))
                    base_objs = row_ring
                fused_objs = with_cfg(base_objs, cfg, True)
                f0 = fused_objs[0]
                # Correctness: scan block maxima vs the old scan (bit-identity expected for the default config on
                # the full vocab), and tokens vs old / exact.
                h8 = H_real[:8].contiguous()
                ov_new, _ = scan_only(f0, h8)
                ov_old, _ = scan_only(old, h8)
                fin = torch.isfinite(ov_old)
                chk = {"kind": "check", "variant": label, "cfg": name,
                       "scan_max_abs_diff_vs_old": float((ov_new[fin] - ov_old[fin]).abs().max()),
                       "scan_bit_identical": bool(torch.equal(ov_new, ov_old))}
                for sname, H in sets.items():
                    ft = tokens(f0, H)
                    chk[f"{sname}_fused_eq_old"] = round(float((ft == old_toks[sname]).float().mean()), 5)
                    chk[f"{sname}_fused_vs_exact_full"] = round(float((ft == refs[sname]).float().mean()), 5)
                    if ids is not None:
                        chk[f"{sname}_fused_vs_exact_subset"] = round(float((ft == sub_refs[sname]).float()
                                                                            .mean()), 5)
                emit(rows, chk)
            except Exception as ex:  # noqa: BLE001
                emit(rows, {"kind": "error", "variant": label, "cfg": name, "stage": "build/check",
                            "error": repr(ex)[:400]})
                continue
            for m in ms:
                if time.time() - t_start > args.budget_s:
                    emit(rows, {"kind": "timing", "variant": label, "cfg": name, "M": m, "skipped": "time budget"})
                    continue
                h = H_real[:m].contiguous()
                row = {"kind": "timing", "variant": label, "cfg": name, "M": m, "k": old.k}
                try:
                    if cfg == configs[0] or n is not None and cfg == sub_configs[0]:
                        row["old_us"] = time_us(old_ring, lambda o, x: o.top_tokens(x), h)
                        row["old_scan_us"] = time_us(old_ring, scan_only, h)
                    row["fused_us"] = time_us(fused_objs, lambda o, x: o.top_tokens(x), h)
                    row["fused_scan_us"] = time_us(fused_objs, scan_only, h)
                    row["merge_rescore_us"] = round(row["fused_us"] - row["fused_scan_us"], 2)
                    row["scan_gbs"] = round(bytes_scan / row["fused_scan_us"] / 1e3, 1)
                    row["scan_vs_floor"] = round(floor_us / row["fused_scan_us"], 3)
                    if base_us.get(m):
                        row["speedup_vs_bf16"] = round(base_us[m] / row["fused_us"], 3)
                    key = (m,)
                    if key not in best or row["fused_us"] < best[key][0]:
                        best[key] = (row["fused_us"], name)
                except Exception as ex:  # noqa: BLE001
                    row["error"] = repr(ex)[:400]
                emit(rows, row)
            del fused_objs
            torch.cuda.empty_cache()
        summary["best"][label] = {f"M{m}": {"fused_us": v[0], "cfg": v[1]} for (m,), v in sorted(best.items())}
        del old_ring, row_ring, tiled_ring, old, tiled_base
        torch.cuda.empty_cache()
    # old-vs-fused per M at the default config, for the headline
    for r in rows:
        if r.get("kind") == "timing" and "old_us" in r and "fused_us" in r:
            summary.setdefault("old_vs_fused_default", {}).setdefault(r["variant"], {})[f"M{r['M']}"] = {
                "old_us": r["old_us"], "fused_us": r["fused_us"], "saved_us": round(r["old_us"] - r["fused_us"], 2)}
    summary["wall_s"] = round(time.time() - t_start, 1)
    summary["note"] = ("Agreement is on synthetic activations; acceptance with real hidden states (and the subset's "
                       "coverage of real drafts) needs a serving run.")
    emit(rows, summary)
    with open(os.path.join(out_dir, "draft_head_scan_v2.json"), "w") as f:
        json.dump({"info": info, "rows": rows}, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
