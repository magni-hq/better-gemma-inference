"""Image patch ``verify_head``: cheaper target LM head (exact softcap LUT; certified INT8 scan for few greedy rows).

Target: ``vllm/v1/worker/gpu/model_runner.py`` (vLLM v0.33.0, Model Runner V2). This file is ALSO the runtime
(loaded by path, only when one of its env switches is set).

Upstream (``LogitsProcessor.forward``): cuBLAS BF16 logits [M, 262144], then the final softcap as three elementwise
passes (/cap, tanh, *cap). ``setup(model)`` overrides ``forward`` on the target's LogitsProcessor instance, so the
multimodal wrapper around it (``gemma4_mm.compute_logits``: suppress_tokens index_fill) is untouched:
  * ``G4_VERIFY_HEAD_LUT=1``: the same GEMM, softcap as one in-place pass through a 65536-entry table made by running
    the upstream ops on every BF16 bit pattern: bit-identical logits for any sampling mode.
  * ``G4_VERIFY_HEAD_Q=int8``: only when ``arm`` saw a batch that consumes nothing but the argmax (every request at
    temperature 0, no logprobs / logits processing / grammar / sampling mask / NaN counting / entropy rule) and
    M <= ``G4_VERIFY_HEAD_Q_MAX_M`` (default 104; above, the LUT path wins): INT8 (group 128) weight-only scan with
    BF16 activations -> upper bounds U_j = q_j + ||x|| * e_j (e_j = ||w_j - w^_j|| plus fp32 accumulation slack for both
    GEMMs) -> top K by U -> exact BF16 rescore (fp32 dot, BF16, LUT). Returned logits: -inf except the K exact values.
    Certificate: the largest U outside the K, rounded to BF16 and capped (both monotone), is strictly below the best
    rescored value. Rows that fail get their full BF16 logits from ``_fallback``, always launched (no host sync), whose
    programs return at once when no row of their tile failed. Suppressed token ids never enter the scan (U = -inf).
The argmax equals the upstream one up to BF16 rounding of the head's fp32 dot (a different reduction order, as any
change of GEMM kernel). kernels/verify_head_cert.py: quantizing the activations (FP8 / INT8) breaks the certificate.
"""

from __future__ import annotations

import pathlib

NAME = "verify_head"
MODULE = "vllm"
RELPATH = "v1/worker/gpu/model_runner.py"
MARKER = "# g4bench:verify_head"
ENV_LUT, ENV_Q, ENV_MAX_M, ENV_STATS = ("G4_VERIFY_HEAD_LUT", "G4_VERIFY_HEAD_Q", "G4_VERIFY_HEAD_Q_MAX_M",
                                        "G4_VERIFY_HEAD_STATS")
ENVS = (ENV_LUT, ENV_Q, ENV_MAX_M, ENV_STATS)
RUNTIME_PATH = str(pathlib.Path(__file__).resolve())

HELPER_ANCHOR = """\


class GPUModelRunner(LoRAModelRunnerMixin):
"""
HELPER_TEMPLATE = '''\


{marker} (g4inference-optimization-lab image patch): cheaper target LM head when
# {lut} / {q} is set (runtime: {runtime}). Unset: upstream.
_G4_VH = []


def _g4_vh(event, *args):
    if not _G4_VH:
        import os

        mod = None
        if any(os.environ.get(e, "").strip() not in ("", "0") for e in ("{lut}", "{q}")):
            import importlib.util

            spec = importlib.util.spec_from_file_location("g4_verify_head", {runtime!r})
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        _G4_VH.append(mod)
    if _G4_VH[0] is not None:
        getattr(_G4_VH[0], event)(*args)
'''
LOAD_ANCHOR = """\
                    self.speculator.load_model(self.model)
"""
LOAD_ADD = f"""\
                    _g4_vh("setup", self.model)  {MARKER}
"""
LOGITS_ANCHOR = """\
            logits = self.model.compute_logits(sample_hidden_states)
"""
LOGITS_ADD = f"""\
            _g4_vh("arm", self, input_batch, grammar_output)  {MARKER}
"""


class PatchError(RuntimeError):
    pass


def edits(runtime_path: str = RUNTIME_PATH) -> tuple[tuple[str, str], ...]:
    helper = HELPER_TEMPLATE.format(marker=MARKER, lut=ENV_LUT, q=ENV_Q, runtime=runtime_path)
    return ((HELPER_ANCHOR, helper + HELPER_ANCHOR), (LOAD_ANCHOR, LOAD_ADD + LOAD_ANCHOR),
            (LOGITS_ANCHOR, LOGITS_ADD + LOGITS_ANCHOR))


def patch_text(src: str, runtime_path: str = RUNTIME_PATH) -> tuple[str, bool]:
    """Return (patched source, changed). Idempotent; raises PatchError unless each anchor occurs exactly once."""
    eds = edits(runtime_path)
    if MARKER in src:
        for _, new in eds:
            if src.count(new) != 1:
                raise PatchError(f"{NAME}: file carries the marker but a patched block is missing or duplicated")
        return src, False
    out = src
    for anchor, new in eds:
        n = out.count(anchor)
        if n != 1:
            raise PatchError(f"{NAME}: anchor found {n} times (expected exactly 1):\n{anchor}")
        out = out.replace(anchor, new, 1)
    return out, True


# ------------------------------------------------------------------------------------------------------ runtime
G = 128                       # INT8 scale group along the hidden dimension
torch = triton = tl = None
if not __name__.startswith("g4patch_"):   # apply.py (image build) only needs patch_text
    try:
        import torch
        import triton
        import triton.language as tl
    except ImportError:       # CPU tests of the text patch
        torch = triton = tl = None

if triton is not None:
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


def cap_chain(v, cap: float):
    """LogitsProcessor.forward's softcap, verbatim ops (each rounds to the tensor's dtype)."""
    v = v / cap
    v = torch.tanh(v)
    return v * cap


def build_lut(cap: float, dev):
    bits = torch.arange(65536, device=dev, dtype=torch.int32).to(torch.int16)
    return cap_chain(bits.view(torch.bfloat16), cap).contiguous()


def lut_inplace(logits, lut):
    n = logits.numel()
    if n:
        _lut_inplace[(triton.cdiv(n, 4096),)](logits.view(torch.int16), lut.view(torch.int16), n, BLOCK=4096,
                                              num_warps=8)
    return logits


def tile(m: int) -> tuple[int, int, int, int]:
    """(BLOCK_M, BLOCK_N, warps, stages): winners of kernels/verify_head_q_bench.py (run cbb0a9)."""
    return (16, 128, 4, 3) if m <= 16 else (32, 128, 4, 3) if m <= 80 else (64, 128, 4, 2)


class QHead:
    def __init__(self, W, cap: float, suppress=(), topt: int = 2, k: int = 32):
        self.W, self.topt, self.k = W, topt, k
        self.V, self.D = W.shape
        if self.V % 128 or self.D % 256 or W.dtype != torch.bfloat16 or not W.is_contiguous():
            raise RuntimeError(f"{NAME}: unsupported head {tuple(W.shape)} {W.dtype}")
        self.NG = self.D // G
        self.lut = build_lut(cap, W.device)
        # D products accumulated in fp32, once in the scan and once in the exact head: gamma_D each, doubled.
        gamma = 4 * self.D * 2.0**-24
        self.q = torch.empty((self.V, self.D), device=W.device, dtype=torch.int8)
        self.s = torch.empty((self.NG, self.V), device=W.device, dtype=torch.float32)
        self.en = torch.empty(self.V, device=W.device, dtype=torch.float32)
        for a in range(0, self.V, 8192):
            Wf = W[a:a + 8192].float().view(-1, self.NG, G)
            s = (Wf.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-30)
            q = torch.round(Wf / s).clamp(-127, 127)
            self.en[a:a + 8192] = ((Wf - q * s).flatten(1).norm(dim=1) * (1 + 1e-3)
                                   + Wf.flatten(1).norm(dim=1) * gamma + 1e-6)
            self.q[a:a + 8192] = q.to(torch.int8).flatten(1)
            self.s[:, a:a + 8192] = s[..., 0].t()
        if len(suppress):     # U = -inf: never a candidate (the mm wrapper sets these logits to -inf anyway)
            self.en[torch.as_tensor(list(suppress), device=W.device, dtype=torch.long)] = float("-inf")
        self.fails = None     # [failed rows, rows] on the device when statistics are on

    def scan(self, x):
        M, dev = x.shape[0], x.device
        xn = x.float().norm(dim=1).mul_(1 + 1e-3).clamp_(min=1e-6)
        bm, bn, warps, stages = tile(M)
        num_m, nb = triton.cdiv(M, bm), self.V // bn
        u = torch.empty(M, nb * self.topt, device=dev, dtype=torch.float32)
        ii = torch.empty(M, nb * self.topt, device=dev, dtype=torch.int32)
        r = torch.empty(M, nb, device=dev, dtype=torch.float32)
        _scan[(nb * num_m,)](x, xn, self.q, self.s, self.en, u, ii, r, M, x.stride(0), K=self.D, NGRP=self.NG, GS=G,
                             NVOC=self.V, TOPT=self.topt, DEQ=False, BLOCK_M=bm, BLOCK_N=bn, NUM_M=num_m,
                             num_warps=warps, num_stages=stages)
        tv, tp = torch.topk(u, self.k + 1, dim=1)
        ids = ii.gather(1, tp[:, :self.k]).contiguous()
        rest = torch.maximum(r.amax(1), tv[:, self.k])
        ex = torch.empty(M, self.k, device=dev, dtype=torch.bfloat16)
        _rescore[(M, self.k // 8)](x, self.W, ids, self.lut, ex, x.stride(0), K=self.D, KC=8, NC=self.k, BD=256,
                                   num_warps=4)
        bits = rest.to(torch.bfloat16).view(torch.int16).long() & 0xFFFF
        ok = self.lut[bits].float() < ex.float().amax(1)      # NaN compares false -> fallback
        return ids, ex, ok

    def __call__(self, x):
        M = x.shape[0]
        ids, ex, ok = self.scan(x)
        logits = torch.full((M, self.V), float("-inf"), device=x.device, dtype=torch.bfloat16)
        logits.scatter_(1, ids.long(), ex)
        _fallback[(self.V // 128, triton.cdiv(M, 32))](
            x, self.W, ok.to(torch.int8), self.lut, logits, M, x.stride(0), K=self.D, NVOC=self.V, BLOCK_M=32,
            BLOCK_N=128, BLOCK_K=64, num_warps=4, num_stages=3)
        if self.fails is not None:
            self.fails[0] += (~ok).sum()
            self.fails[1] += M
        return logits


class State:
    def __init__(self):
        self.armed = False
        self.calls = {"q": 0, "lut": 0, "upstream": 0}
        self.qhead = None
        self.max_m = 0
        self.stats_every = 0


STATE = State()


def _log(msg: str) -> None:
    import logging
    logging.getLogger("vllm.g4bench.verify_head").info("g4bench verify_head: %s", msg)


def argmax_only(runner, input_batch, grammar_output) -> bool:
    """True iff the sampler consumes nothing but each row's argmax (host state only)."""
    import numpy as np
    if grammar_output is not None or getattr(runner, "batch_sharder", None) is not None:
        return False
    n = int(input_batch.num_reqs)
    sampler = runner.sampler
    if n == 0 or sampler is None or sampler.compute_nans or getattr(sampler, "return_sampling_mask", False):
        return False
    idx = np.asarray(input_batch.idx_mapping_np[:n])
    if np.any(sampler.sampling_states.temperature.np[idx] != 0.0) or np.any(sampler.needs_logits_processing[idx]):
        return False
    if sampler.get_logprobs_dims(idx) is not None:
        return False
    rs = getattr(runner, "rejection_sampler", None)
    return not (rs is not None and getattr(rs, "fly_window_size", None))


def arm(runner, input_batch, grammar_output) -> None:
    STATE.armed = STATE.qhead is not None and argmax_only(runner, input_batch, grammar_output)


def make_forward(lp, lm_head, lut, st: State):
    orig = lp.forward

    def forward(head, hidden_states, embedding_bias=None, skip_gather=False):
        armed, st.armed = st.armed, False
        if head is not lm_head or embedding_bias is not None or skip_gather:
            return orig(head, hidden_states, embedding_bias, skip_gather)
        x = hidden_states
        if armed and x.dim() == 2 and 0 < x.shape[0] <= st.max_m and x.dtype == torch.bfloat16:
            st.calls["q"] += 1
            out = st.qhead(x.contiguous())
        elif lut is not None:
            st.calls["lut"] += 1
            out = lp._get_logits(x, head, embedding_bias, skip_gather)
            if out.dtype == torch.bfloat16 and out.is_contiguous():
                out = lut_inplace(out, lut)
            else:
                out = cap_chain(out, lp.soft_cap)
        else:
            st.calls["upstream"] += 1
            return orig(head, x, embedding_bias, skip_gather)
        if st.stats_every and sum(st.calls.values()) % st.stats_every == 0:
            f = st.qhead.fails.tolist() if st.qhead is not None and st.qhead.fails is not None else None
            _log(f"calls {st.calls} uncertified rows / rows {f}")
        return out

    return forward


def setup(model) -> None:
    import os
    lps = [(m, m.logits_processor) for m in model.modules()
           if hasattr(m, "lm_head") and getattr(m, "logits_processor", None) is not None]
    if len(lps) != 1:
        raise RuntimeError(f"{NAME}: {len(lps)} modules with lm_head + logits_processor (expected 1)")
    owner, lp = lps[0]
    head = owner.lm_head
    W = head.weight.data
    if (not lp.soft_cap or lp.scale != 1.0 or getattr(head, "tp_size", 1) != 1 or lp.logits_as_input
            or getattr(lp, "head_dtype", None) not in (None, torch.bfloat16) or W.dtype != torch.bfloat16
            or lp.org_vocab_size != W.shape[0]):
        raise RuntimeError(f"{NAME}: unsupported target head {tuple(W.shape)} {W.dtype} soft_cap {lp.soft_cap}")
    lut = None
    if os.environ.get(ENV_LUT, "").strip() not in ("", "0"):
        lut = build_lut(lp.soft_cap, W.device)
        probe = torch.arange(65536, device=W.device, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        if not torch.equal(lut_inplace(probe.clone(), lut).view(torch.int16),
                           cap_chain(probe, lp.soft_cap).view(torch.int16)):
            raise RuntimeError(f"{NAME}: softcap table differs from the upstream ops")
    q = os.environ.get(ENV_Q, "").strip()
    if q not in ("", "0"):
        if q != "int8":
            raise ValueError(f"{ENV_Q}={q!r}: expected int8")
        STATE.max_m = int(os.environ.get(ENV_MAX_M, "").strip() or 104)
        STATE.qhead = QHead(W, lp.soft_cap, suppress=getattr(model, "_suppress_token_ids", None) or ())
        g = torch.Generator(device=W.device).manual_seed(0)
        for m in (1, 2, 16, 17, 32, 65, 80, 81, 96, STATE.max_m):   # compile every tile / specialization now
            if m <= STATE.max_m:
                STATE.qhead(torch.randn(m, W.shape[1], device=W.device, generator=g).to(torch.bfloat16))
    STATE.stats_every = int(os.environ.get(ENV_STATS, "").strip() or 0)
    if STATE.stats_every and STATE.qhead is not None:
        STATE.qhead.fails = torch.zeros(2, dtype=torch.int64, device=W.device)
    lp.forward = make_forward(lp, head, lut, STATE)
    torch.cuda.empty_cache()
    _log(f"lut {lut is not None} q {q or None} max_m {STATE.max_m} head {tuple(W.shape)} soft_cap {lp.soft_cap}")
