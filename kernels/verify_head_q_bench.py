"""Kernel lab: certified W8A16 (INT8, group 128) scan + exact BF16 rescore for the target's verify LM head.

verify_head_cert.py (results/kernels/*verify_head_cert-1fb107) showed that only weight-only quantization keeps the
Cauchy-Schwarz certificate tight: INT8 group-128 weights, BF16 activations, radius r_j = ||x|| * ||w_j - w^_j||
certified 6144 / 6144 real hidden rows with a top-32 shortlist (activation quantization: 69-88 %). v1 of this lab
(`…-fdebba`): 10240 / 10240 argmaxes equal, 10237 certified, none certified-but-wrong; the v1 kernel (blocked radius
accumulator) only won at M <= 100. v2: one accumulator, two kernel variants, the softcap as one exact LUT pass.

What the patch replaces: vLLM computes F.linear (cuBLAS, BF16 [M, V]) and then the softcap as three BF16 elementwise
passes (/cap, tanh, *cap: 0.62 ms per step at 310 rows in the 1K x 64 profile) before the greedy argmax.
  * exact path ("lut"): F.linear + ONE in-place pass through a 65536-entry table built from vLLM's own three ops on
    every BF16 value (bit-identical by construction).
  * quantized path ("q"): Triton scan (variant A: per-group dot + scale FMA; B: int8 -> bf16 dequant in registers)
    -> per-tile top-T upper bounds U = q + ||x|| e_j and the tile's (T+1)-th U -> topk(K+1) -> exact rescore of K
    rows (fp32 dot -> BF16 -> LUT) -> logits = -inf except the K rescored values; certificate: LUT(bf16(rest bound))
    < best, else a device-gated BF16 fallback kernel rewrites that row's full logits (no host sync).
Reference: F.linear -> /cap, tanh, *cap -> argmax (first max).

    g4bench modal script --path kernels/verify_head_q_bench.py --execute [-- --ms 1,65,100,176,320]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(__file__))
from verify_head_cert import HIDDEN_PATH, load_head, target_path, gtime  # noqa: E402

V, D, G = 262144, 3840, 128
NG = D // G
OUT = Path(os.environ.get("G4_OUT_DIR", "."))
RES: dict = {}


def emit(k, v):
    RES[k] = v
    print(json.dumps({k: v}), flush=True)
    (OUT / "verify_head_q_bench.json").write_text(json.dumps(RES, indent=1))


@triton.jit
def _scan(X, XN, Q, S, EN, OUT_U, OUT_I, OUT_R, M, sxm,
          K: tl.constexpr, NGRP: tl.constexpr, GS: tl.constexpr, NVOC: tl.constexpr, TOPT: tl.constexpr,
          DEQ: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, NUM_M: tl.constexpr):
    pid = tl.program_id(0)
    pid_m = pid % NUM_M          # row tiles of one vocab tile run back to back (weight tile reuse in L2)
    pid_n = pid // NUM_M
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    ks = tl.arange(0, GS)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for g in range(NGRP):
        x = tl.load(X + offs_m[:, None] * sxm + g * GS + ks[None, :], mask=m_mask[:, None], other=0.0)
        q = tl.load(Q + rows[None, :] * K + g * GS + ks[:, None])          # [GS, BLOCK_N] int8
        s = tl.load(S + g * NVOC + rows)
        if DEQ:
            acc += tl.dot(x, (q.to(tl.float32) * s[None, :]).to(tl.bfloat16))
        else:
            acc += tl.dot(x, q.to(tl.bfloat16)) * s[None, :]                # int8 -> bf16 is exact
    xn = tl.load(XN + offs_m, mask=m_mask, other=0.0)
    u = acc + xn[:, None] * tl.load(EN + rows)[None, :]
    cols = tl.arange(0, BLOCK_N)
    nb = NVOC // BLOCK_N
    ncand = nb * TOPT
    for t in tl.static_range(TOPT):
        v, i = tl.max(u, axis=1, return_indices=True)
        tl.store(OUT_U + offs_m * ncand + pid_n * TOPT + t, v, mask=m_mask)
        tl.store(OUT_I + offs_m * ncand + pid_n * TOPT + t, pid_n * BLOCK_N + i, mask=m_mask)
        u = tl.where(cols[None, :] == i[:, None], float("-inf"), u)
    tl.store(OUT_R + offs_m * nb + pid_n, tl.max(u, axis=1), mask=m_mask)


@triton.jit
def _rescore(X, W, IDS, LUT, OUT, sxm, K: tl.constexpr, KC: tl.constexpr, NC: tl.constexpr, BD: tl.constexpr):
    # program (row m, candidate chunk c): fp32 dots of x_m with KC BF16 head rows -> BF16 -> softcap LUT.
    m = tl.program_id(0)
    c = tl.program_id(1)
    j = c * KC + tl.arange(0, KC)
    ids = tl.load(IDS + m * NC + j).to(tl.int64)
    acc = tl.zeros((KC,), dtype=tl.float32)
    for d0 in range(0, K, BD):
        ds = d0 + tl.arange(0, BD)
        x = tl.load(X + m * sxm + ds).to(tl.float32)
        w = tl.load(W + ids[:, None] * K + ds[None, :]).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)
    bits = acc.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    tl.store(OUT + m * NC + j, tl.load(LUT + bits))


@triton.jit
def _lut_inplace(L, LUT, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    msk = offs < N
    b = tl.load(L + offs, mask=msk).to(tl.int32) & 0xFFFF
    tl.store(L + offs, tl.load(LUT + b), mask=msk)


@triton.jit
def _fallback(X, W, OK, LUT, LOGITS, M, sxm, K: tl.constexpr, NVOC: tl.constexpr,
              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # Device-gated exact head for uncertified rows: a tile whose rows are all certified returns at once.
    pid_n = tl.program_id(0)
    offs_m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    bad = (tl.load(OK + offs_m, mask=m_mask, other=1) == 0) & m_mask
    if tl.sum(bad.to(tl.int32)) == 0:
        return
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(X + offs_m[:, None] * sxm + ks[None, :], mask=m_mask[:, None], other=0.0)
        w = tl.load(W + rows[None, :] * K + ks[:, None])
        acc += tl.dot(x, w)
    bits = acc.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    tl.store(LOGITS + offs_m[:, None] * NVOC + rows[None, :], tl.load(LUT + bits), mask=bad[:, None])


def cap_chain(v_bf16: torch.Tensor, cap: float) -> torch.Tensor:   # vLLM LogitsProcessor.forward, verbatim ops
    v = v_bf16 / cap
    v = torch.tanh(v)
    return v * cap


def build_lut(cap: float, dev) -> torch.Tensor:
    allv = torch.arange(65536, device=dev, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    return cap_chain(allv, cap).contiguous()        # [65536] bf16, indexed by the input's bit pattern


def lut_inplace(logits: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    n = logits.numel()
    _lut_inplace[(triton.cdiv(n, 4096),)](logits.view(torch.int16), lut.view(torch.int16), n, BLOCK=4096,
                                          num_warps=8)
    return logits


class QHead:
    def __init__(self, W: torch.Tensor, cap: float, deq: bool, topt=2, k=32, bn=128, bm=32, warps=4, stages=3):
        self.W, self.cap, self.deq, self.topt, self.k, self.bn, self.bm = W, cap, deq, topt, k, bn, bm
        self.warps, self.stages = warps, stages
        self.lut = build_lut(cap, W.device)
        qs, ss, es = [], [], []
        for r0 in range(0, V, 16384):         # chunked: small temporaries
            Wf = W[r0:r0 + 16384].float().view(-1, NG, G)
            s = (Wf.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-30)
            q = torch.round(Wf / s).clamp(-127, 127)
            deqv = (q * s).to(torch.bfloat16).float() if deq else q * s
            es.append((Wf - deqv).flatten(1).norm(dim=1))
            qs.append(q.to(torch.int8).flatten(1))
            ss.append(s[..., 0])
        self.q = torch.cat(qs).contiguous()
        self.s = torch.cat(ss).t().contiguous()                          # [NG, V]
        # Rigorous fp32 slack: scan and cuBLAS each accumulate D products, |error| <= gamma_D * ||x|| * ||w_j|| with
        # gamma_D = D * 2^-24 = 2.3e-4 (doubled per side for truncating accumulation), folded into the radius.
        wn = torch.cat([W[r:r + 16384].float().norm(dim=1) for r in range(0, V, 16384)])
        self.en = (torch.cat(es) * (1 + 1e-3) + wn * 4 * D * 2.0**-24 + 1e-6).contiguous()

    def configure(self, bm, bn, warps, stages):
        h = QHead.__new__(QHead)
        h.__dict__.update(self.__dict__)
        h.bm, h.bn, h.warps, h.stages = bm, bn, warps, stages
        return h

    def __call__(self, x: torch.Tensor, force_fail: bool = False):
        M = x.shape[0]
        dev = x.device
        xn = x.float().norm(dim=1).mul_(1 + 1e-3)
        num_m = triton.cdiv(M, self.bm)
        nb = V // self.bn
        nc = nb * self.topt
        u = torch.empty(M, nc, device=dev, dtype=torch.float32)
        ii = torch.empty(M, nc, device=dev, dtype=torch.int32)
        r = torch.empty(M, nb, device=dev, dtype=torch.float32)
        _scan[(nb * num_m,)](x, xn, self.q, self.s, self.en, u, ii, r, M, x.stride(0), K=D, NGRP=NG, GS=G, NVOC=V,
                             TOPT=self.topt, DEQ=self.deq, BLOCK_M=self.bm, BLOCK_N=self.bn, NUM_M=num_m,
                             num_warps=self.warps, num_stages=self.stages)
        tv, tp = torch.topk(u, self.k + 1, dim=1)
        ids = ii.gather(1, tp[:, :self.k]).contiguous()
        rest = torch.maximum(r.amax(1), tv[:, self.k]) 
        ex = torch.empty(M, self.k, device=dev, dtype=torch.bfloat16)
        _rescore[(M, self.k // 8)](x, self.W, ids, self.lut, ex, x.stride(0), K=D, KC=8, NC=self.k, BD=256,
                                   num_warps=4)
        best = ex.float().amax(1)
        bits = rest.to(torch.bfloat16).view(torch.int16).long() & 0xFFFF
        ok = self.lut[bits].float() < best
        if force_fail:
            ok = torch.zeros_like(ok)
        logits = torch.full((M, V), float("-inf"), device=dev, dtype=torch.bfloat16)
        logits.scatter_(1, ids.long(), ex)
        _fallback[(V // 128, triton.cdiv(M, 32))](x, self.W, ok.to(torch.int8), self.lut, logits, M, x.stride(0),
                                                  K=D, NVOC=V, BLOCK_M=32, BLOCK_N=128, BLOCK_K=64, num_warps=4,
                                                  num_stages=3)
        return logits, ok


def reference(x, W, cap):
    return cap_chain(F.linear(x, W), cap)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="1,32,65,100,135,176,320")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--rows", type=int, default=10240)
    a = ap.parse_args()
    dev = torch.device("cuda")
    emit("gpu", torch.cuda.get_device_name())
    W, cap = load_head(target_path(), dev)
    H = torch.load(HIDDEN_PATH)[:a.rows].to(dev)
    # 1. LUT exactness: every BF16 bit pattern, and real logits, bitwise.
    lut = build_lut(cap, dev)
    allv = torch.arange(65536, device=dev, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).clone()
    ref_all = cap_chain(allv, cap)
    got_all = lut_inplace(allv.clone().view(1, -1), lut).view(-1)
    same = (ref_all.view(torch.int16) == got_all.view(torch.int16)).all().item()
    xr = H[:64].contiguous()
    lg = F.linear(xr, W)
    same_real = (cap_chain(lg, cap).view(torch.int16) == lut_inplace(lg.clone(), lut).view(torch.int16)).all().item()
    emit("lut_bitwise", {"all_65536": bool(same), "real_64_rows": bool(same_real)})
    # 2. accuracy / certificate per variant (default tile), and the forced fallback path
    heads = {}
    for deq in (False, True):
        h = QHead(W, cap, deq, k=a.k)
        heads[deq] = h
        agree = cert = n = 0
        for i in range(0, H.shape[0], 256):
            x = H[i:i + 256].contiguous()
            lg, ok = h(x)
            tok, ref = lg.argmax(-1), reference(x, W, cap).argmax(-1)
            agree += int((tok == ref).sum())
            cert += int(ok.sum())
            n += x.shape[0]
        x = H[:96].contiguous()
        lg, _ = h(x, force_fail=True)
        fb = int((lg.argmax(-1) == reference(x, W, cap).argmax(-1)).sum())
        emit(f"accuracy_deq{int(deq)}", {"rows": n, "k": a.k, "argmax_agree": agree, "certified": cert,
                                         "forced_fallback_agree_of_96": fb})
    configs = [(16, 128, 4, 3), (32, 128, 4, 3), (32, 128, 4, 4), (32, 256, 8, 3), (64, 128, 8, 3), (64, 64, 4, 3),
               (64, 128, 4, 2), (128, 128, 8, 2), (64, 256, 8, 2)]
    timing = {}
    for m in [int(v) for v in a.ms.split(",")]:
        x = H[:m].contiguous()
        row = {"bf16_head": gtime(lambda: F.linear(x, W)),
               "upstream_head+cap": gtime(lambda: reference(x, W, cap)),
               "head+lut": gtime(lambda: lut_inplace(F.linear(x, W), lut))}
        best = (None, None)
        for deq in (False, True):
            for (bm, bn, wp, st) in configs:
                if bm > max(16, triton.next_power_of_2(m)) and bm != 16:
                    continue
                tag = f"{'B' if deq else 'A'}_m{bm}n{bn}w{wp}s{st}"
                try:
                    h = heads[deq].configure(bm, bn, wp, st)
                    lg, _ = h(x)
                    if not bool((lg.argmax(-1) == reference(x, W, cap).argmax(-1)).all()):
                        row[tag] = "mismatch"
                        continue
                    t = gtime(lambda: h(x))
                    row[tag] = t
                    if best[0] is None or t < best[0]:
                        best = (t, tag)
                except Exception as e:  # noqa: BLE001
                    row[tag] = repr(e)[:80]
        row["q_best"], row["q_best_cfg"] = best
        if best[0]:
            row["saved_us_q_vs_upstream"] = round(row["upstream_head+cap"] - best[0], 1)
        row["saved_us_lut_vs_upstream"] = round(row["upstream_head+cap"] - row["head+lut"], 1)
        timing[m] = row
        print(json.dumps({"M": m, **{k: v for k, v in row.items() if k[:2] not in ("A_", "B_")}}), flush=True)
    emit("timing_us", timing)
    return 0


if __name__ == "__main__":
    sys.exit(main())
