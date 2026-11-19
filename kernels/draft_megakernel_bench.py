"""Kernel lab: one Gemma 4 12B MTP draft pass as ONE persistent launch (kernels/draft_megakernel.py) vs today's
composition of ~45 kernels, both in CUDA graphs, plus numerics against the PyTorch reference
(kernels/draft_megakernel_ref.py).

Run on Modal inside the pinned vLLM image:
    g4bench modal script --path kernels/draft_megakernel_bench.py --execute -- --quick
    g4bench modal script --path kernels/draft_megakernel_bench.py --execute [-- --ms 1,2,4 --ctx 1024,8192]
    ... -- --configs "pipe=3;pipe=3,dot=1;warps=4,ctas_per_sm=2"   (extra MKConfig strings, timed per point;
                                                                    add timing=1 to one for its stage breakdown)
Writes $G4_OUT_DIR/draft_megakernel_bench.jsonl (one JSON line per record, appended as it goes, so a crash or hang
keeps everything before it) + draft_megakernel_bench.json (all records) and prints the same lines.

Weights: the real draft (google/gemma-4-12B-it-assistant @ pinned revision, from the HF cache / small download) and
the TARGET embedding [262144, 3840] (google/gemma-4-12B-it, cache only: one tensor read from its shard), each with a
synthetic fallback (``--synthetic`` forces both). FP8 copies: draft_megakernel_ref.quantize_fp8 (= mtp_draft_fp8's
quantizer); INT4 head: mtp_draft_head_q.DraftHeadQ (the serving object; the megakernel uses the same INT4 copy).
Target KV: synthetic pages in TRITON_ATTN layout (block 16 sliding / 64 full, shuffled blocks), M rows with
contexts ctx - 37 r. Positions/seq_lens fixed across passes, as in serving (Gemma4Speculator).

Timed (CUDA graphs; one graph of 1 pass replayed, and one graph of --passes passes = the per-step draft loop; the
in-place feedback tok -> next token, h_in -> backbone hidden is part of every pass):
  comp   the serving composition: W8A16 Triton linears (w8a16_gemv), torch.compile'd glue for the norm /
         residual / RoPE / GELU*up groups (what Inductor fuses in vLLM; eager torch with --eager-glue), vLLM's
         unified_attention (3D split-K path + reduce, segments as the sm_120 backend picks), DraftHeadQ INT4 v1
         (scan + torch.topk + rescore), and the two input-update copies.
  mk     DraftMegakernel (one launch per pass), default config + --configs.
  For M = 1 (and --variants all): mk timing=1 phase breakdown (%globaltimer per CTA and barrier), mk work=0
  (barriers only = pure synchronisation cost) and mk prefetch=1 (KV-page L2 prefetch).
Numerics (--eval-sets sets x M rows, eager runs; inputs are CHAINED by default: the BF16 reference's own (token,
bb) after one pass from random inputs, i.e. what passes 2..12 see; --random-inputs for the raw random ones): hidden dh/bb vs the reference with the SAME
FP8 weights (kernel error) and vs the BF16 reference (+ quantization), token agreement with the BF16 argmax
(upstream), mk vs comp, and each head vs its exact torch twin on the kernel's own dh (head algorithm check).
numerics_diag: residual RMS and FP8-vs-BF16 drift per layer, mean max attention probability per layer
(near 1 = argmax-like attention over the synthetic KV, which amplifies any q change; tune --k-std), and dh
drift with FP8 in only one linear group at a time.
Self-checks: mk deterministic (bitwise), a graph of --passes passes == the same number of eager launches (counter
self-reset), spin-timeout flag and counters zero after every run.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from g4bench.patches import mtp_draft_head_q as HQP  # noqa: E402


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


REF = _load("g4_draft_mk_ref", "draft_megakernel_ref.py")
MK = _load("g4_draft_mk", "draft_megakernel.py")
K8 = _load("g4_w8a16_gemv", "w8a16_gemv.py")

DRAFT_REPO, DRAFT_REV = "google/gemma-4-12B-it-assistant", "3b0b0a4a3b31b5556516329227fb55f275c23c9f"
TARGET_REPO, TARGET_REV = "google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d"
BF16 = torch.bfloat16
ARCH = REF.ARCH
OUT_DIR = Path(os.environ.get("G4_OUT_DIR", "."))
ROWS: list = []
T0 = time.time()


def emit(row: dict) -> dict:
    row = {"t_s": round(time.time() - T0, 1), **row}
    ROWS.append(row)
    line = json.dumps(row, default=str)
    print(line, flush=True)
    with open(OUT_DIR / "draft_megakernel_bench.jsonl", "a", encoding="utf-8") as f:
        f.write(line + "\n")
    return row


class Watchdog:
    """Kills the process (os._exit) if a GPU sync does not return in time (a deadlocked persistent kernel), after
    printing where; everything emitted so far is already on disk."""

    def __init__(self, seconds: float, where: str):
        self.t = threading.Timer(seconds, self._fire)
        self.where = where

    def _fire(self):
        emit({"kind": "hang", "where": self.where, "note": "GPU sync did not return; process killed"})
        os._exit(3)

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *a):
        self.t.cancel()


def sync(where: str, seconds: float = 120.0):
    with Watchdog(seconds, where):
        torch.cuda.synchronize()


# ------------------------------------------------------------------------------------------------------- weights
def _snapshot(repo: str, rev: str, patterns, download: bool) -> Path:
    from huggingface_hub import snapshot_download
    try:
        return Path(snapshot_download(repo, revision=rev, allow_patterns=patterns, local_files_only=True))
    except Exception:  # noqa: BLE001
        if not download:
            raise
        return Path(snapshot_download(repo, revision=rev, allow_patterns=patterns))


def load_draft(dev) -> tuple[dict, dict]:
    """Real draft weights as a draft_megakernel_ref weights dict (BF16; "emb" filled later)."""
    from safetensors import safe_open
    root = _snapshot(DRAFT_REPO, DRAFT_REV, ["*.json", "*.safetensors"], download=True)
    t = {}
    for f in sorted(root.glob("*.safetensors")):
        with safe_open(str(f), framework="pt", device="cpu") as fh:
            for n in fh.keys():
                t[n] = fh.get_tensor(n)
    names = sorted(t)

    def get(suffix: str, exclude: str | None = None):
        hits = [n for n in names if (n == suffix or n.endswith("." + suffix)) and (exclude is None or exclude not in n)]
        if len(hits) != 1:
            raise KeyError(f"{suffix}: {hits[:5]}")
        return hits[0]

    used = {}

    def g(suffix, exclude=None):
        n = get(suffix, exclude)
        used[suffix] = n
        return t[n].to(dev, BF16).contiguous()

    w = {"pre": g("pre_projection.weight"), "post": g("post_projection.weight"),
         "final_norm": g("norm.weight", exclude="layers."), "layers": []}
    hn = [n for n in names if n.endswith("embed_tokens.weight") and list(t[n].shape) == [ARCH.vocab, ARCH.hidden]]
    lm = [n for n in names if n.endswith("lm_head.weight")]
    w["head"] = t[(lm or hn)[0]].to(dev, BF16).contiguous()
    used["head"] = (lm or hn)[0]
    for i in range(ARCH.n_layers):
        p = f"layers.{i}."
        lw = {"q": g(p + "self_attn.q_proj.weight"), "o": g(p + "self_attn.o_proj.weight"),
              "gu": torch.cat([g(p + "mlp.gate_proj.weight"), g(p + "mlp.up_proj.weight")], 0).contiguous(),
              "d": g(p + "mlp.down_proj.weight"), "in_ln": g(p + "input_layernorm.weight"),
              "post_attn_ln": g(p + "post_attention_layernorm.weight"),
              "pre_ff_ln": g(p + "pre_feedforward_layernorm.weight"),
              "post_ff_ln": g(p + "post_feedforward_layernorm.weight"), "q_norm": g(p + "self_attn.q_norm.weight")}
        try:
            lw["scalar"] = float(t[get(p + "layer_scalar")].float().reshape(-1)[0])
        except KeyError:
            lw["scalar"] = 1.0
        w["layers"].append(lw)
    shapes = {"pre": list(w["pre"].shape), "post": list(w["post"].shape), "head": list(w["head"].shape),
              "q": [list(lw["q"].shape) for lw in w["layers"]], "gu": list(w["layers"][0]["gu"].shape)}
    meta = {"repo": DRAFT_REPO, "revision": DRAFT_REV, "n_tensors": len(names), "used": used, "shapes": shapes,
            "layer_scalars": [lw["scalar"] for lw in w["layers"]],
            "unused": [n for n in names if n not in used.values()][:40]}
    t.clear()                                              # free the CPU copies
    return w, meta


def load_target_embedding(dev):
    """The target's [262144, 3840] embedding from the HF cache only (never downloads): every cached *.safetensors of
    the pinned snapshot is searched by header for an ``embed_tokens.weight`` of that shape."""
    from safetensors import safe_open
    from huggingface_hub import constants
    root = Path(constants.HF_HUB_CACHE) / ("models--" + TARGET_REPO.replace("/", "--")) / "snapshots" / TARGET_REV
    files = sorted(root.glob("*.safetensors")) if root.is_dir() else []
    seen = []
    for f in files:
        with safe_open(str(f), framework="pt", device="cpu") as fh:
            for n in fh.keys():
                if n.endswith("embed_tokens.weight") and "per_layer" not in n:
                    seen.append((f.name, n))
                    if list(fh.get_slice(n).get_shape()) == [ARCH.vocab, ARCH.backbone]:
                        return fh.get_tensor(n).to(dev, BF16).contiguous(), {"tensor": n, "shard": f.name}
    listing = sorted(p.name for p in root.iterdir())[:20] if root.is_dir() else "missing"
    raise FileNotFoundError(f"target embedding not cached under {root} (files: {listing}; candidates: {seen})")


# --------------------------------------------------------------------------------------------------- composition
def g_embed(emb, tok, h_in, nrm: float):
    return torch.cat([(emb[tok].float() * nrm).to(BF16), h_in], -1)


def g_norm(x, w, eps: float):
    return REF.rms_norm(x, w, eps)


def g_qrope(q, w, cache, pos, nq: int, hd: int, eps: float):
    return REF.apply_rope(REF.rms_norm(q.view(-1, nq, hd), w, eps), pos, cache)


def g_post_attn(a, res, w1, w2, eps: float):
    h = (REF.rms_norm(a, w1, eps).float() + res.float()).to(BF16)
    return h, REF.rms_norm(h, w2, eps)


def g_gelu(gu):
    return REF.gelu_tanh_mul(gu)


def g_post_ff(d, res, w1, scalar: float, w2, eps: float):
    h = ((REF.rms_norm(d, w1, eps).float() + res.float()).to(BF16).float() * scalar).to(BF16)
    return h, REF.rms_norm(h, w2, eps)


GLUE = {"embed": g_embed, "norm": g_norm, "qrope": g_qrope, "post_attn": g_post_attn, "gelu": g_gelu,
        "post_ff": g_post_ff}


class Composition:
    """Today's draft pass, kernel for kernel (see module docstring). ``run()`` = one pass, in place on tok/h_in."""

    def __init__(self, wq: dict, dhq, emb, kv: dict, rope: dict, M: int, normalizer: float, glue: dict,
                 max_ctx: int, sms: int):
        from vllm.v1.attention.ops.triton_unified_attention import unified_attention
        self.ua = unified_attention
        self.wq, self.dhq, self.emb, self.kv, self.rope, self.M, self.nrm, self.glue = (wq, dhq, emb, kv, rope, M,
                                                                                       normalizer, glue)
        dev = emb.device
        self.tok = torch.zeros(M, dtype=torch.int64, device=dev)
        self.h_in = torch.zeros(M, ARCH.backbone, dtype=BF16, device=dev)
        self.pos = torch.zeros(M, dtype=torch.int32, device=dev)
        self.seq = torch.zeros(M, dtype=torch.int32, device=dev)
        self.cu = torch.arange(M + 1, dtype=torch.int32, device=dev)
        self.max_ctx = max_ctx
        self.segs = 64 if M <= (sms - 1) // (16 * 8) else 16       # TritonAttentionMetadataBuilder on sm_120
        self.att = {}
        for typ in ("sliding", "full"):
            kvh = ARCH.kvh_s if typ == "sliding" else ARCH.kvh_f
            hd = ARCH.hd_s if typ == "sliding" else ARCH.hd_f
            self.att[typ] = {"out": torch.empty(M, ARCH.n_heads, hd, dtype=BF16, device=dev),
                             "so": torch.empty(M, ARCH.n_heads, self.segs, hd, dtype=torch.float32, device=dev),
                             "sm": torch.empty(M, ARCH.n_heads, self.segs, dtype=torch.float32, device=dev),
                             "se": torch.empty(M, ARCH.n_heads, self.segs, dtype=torch.float32, device=dev),
                             "desc": torch.ones(1, dtype=torch.float32, device=dev).expand(M, kvh)}
        self.s = {"pre": wq["pre"][1].reshape(-1), "post": wq["post"][1].reshape(-1),
                  "layers": [{k: lw[k][1].reshape(-1) for k in ("q", "o", "gu", "d")} for lw in wq["layers"]]}

    def lin(self, x, pair, s):
        return K8.launch(x, pair[0], s)

    def attention(self, q3, typ):
        k, v, bt = self.kv[typ]
        a = self.att[typ]
        win = (ARCH.window - 1, 0) if typ == "sliding" else (-1, -1)
        self.ua(q=q3, k=k, v=v, out=a["out"], cu_seqlens_q=self.cu, max_seqlen_q=1, seqused_k=self.seq,
                max_seqlen_k=self.max_ctx, softmax_scale=1.0, causal=True, window_size=win, block_table=bt,
                softcap=0, q_descale=None, k_descale=a["desc"], v_descale=a["desc"], seq_threshold_3D=16,
                num_par_softmax_segments=self.segs, softmax_segm_output=a["so"], softmax_segm_max=a["sm"],
                softmax_segm_expsum=a["se"])
        return a["out"]

    def forward(self):
        G, wq, eps = self.glue, self.wq, ARCH.eps
        M = self.M
        x = G["embed"](self.emb, self.tok, self.h_in, self.nrm)
        h = self.lin(x, wq["pre"], self.s["pre"])
        xn = G["norm"](h, wq["layers"][0]["in_ln"], eps)
        for l, lw in enumerate(wq["layers"]):
            typ, hd = ARCH.layer_types[l], ARCH.hd(l)
            sl = self.s["layers"][l]
            q = self.lin(xn, lw["q"], sl["q"])
            q3 = G["qrope"](q, lw["q_norm"], self.rope[typ], self.pos, ARCH.n_heads, hd, eps)
            o = self.attention(q3, typ)
            a = self.lin(o.view(M, -1), lw["o"], sl["o"])
            h, xn2 = G["post_attn"](a, h, lw["post_attn_ln"], lw["pre_ff_ln"], eps)
            act = G["gelu"](self.lin(xn2, lw["gu"], sl["gu"]))
            d = self.lin(act, lw["d"], sl["d"])
            nxt = wq["layers"][l + 1]["in_ln"] if l + 1 < ARCH.n_layers else wq["final_norm"]
            h, xn = G["post_ff"](d, h, lw["post_ff_ln"], float(lw["scalar"]), nxt, eps)
        dh = xn
        bb = self.lin(dh, wq["post"], self.s["post"])
        tok = self.dhq.top_tokens(dh)
        return dh, bb, tok

    def run(self):
        dh, bb, tok = self.forward()
        self.tok.copy_(tok)
        self.h_in.copy_(bb)
        return dh


# ------------------------------------------------------------------------------------------------------- timing
def graph_us(fn, n: int, iters: int) -> float:
    """us per call of one CUDA graph holding ``n`` calls of fn(), replayed ``iters`` times."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    sync("graph warmup")
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    g.replay()
    sync("graph first replay")
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        g.replay()
    en.record()
    sync("graph timing")
    us = st.elapsed_time(en) * 1e3 / (iters * n)
    del g
    return us


# --------------------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="1,2,4")
    ap.add_argument("--ctx", default="1024,8192")
    ap.add_argument("--passes", type=int, default=12, help="passes per graph in the draft-loop timing")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--eval-sets", type=int, default=32, help="random input sets per (M, ctx) for numerics")
    ap.add_argument("--configs", default="", help="';'-separated extra MKConfig strings (k=v,k=v)")
    ap.add_argument("--base-config", default="", help="MKConfig string for the default megakernel")
    ap.add_argument("--variants", default="m1", choices=("m1", "all", "none"),
                    help="timing / barrier-only / no-prefetch variants for M=1 points, all points, or none")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--eager-glue", action="store_true", help="composition glue as eager torch (more launches)")
    ap.add_argument("--no-compose", action="store_true")
    ap.add_argument("--quick", action="store_true", help="M=1, ctx 1024 & 8192, 8 eval sets, 20 iters")
    ap.add_argument("--budget-s", type=float, default=1350.0, help="skip remaining work past this wall time")
    ap.add_argument("--hang-s", type=float, default=180.0, help="watchdog per GPU sync")
    ap.add_argument("--k-std", type=float, default=0.25, help="std of the synthetic target K pages (V: 1)")
    ap.add_argument("--random-inputs", action="store_true",
                    help="numerics on random (token, h_in); default: chained = the BF16 reference's own (token, bb)"
                         " after one pass from random inputs, i.e. what passes 2..12 see")
    args = ap.parse_args()
    if args.quick:
        args.ms, args.eval_sets, args.iters = "1", min(args.eval_sets, 8), min(args.iters, 20)
    ms = [int(x) for x in args.ms.split(",") if x]
    ctxs = [int(x) for x in args.ctx.split(",") if x]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "draft_megakernel_bench.jsonl").write_text("", encoding="utf-8")
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    sms = props.multi_processor_count
    info = {"kind": "info", "gpu": props.name, "sm": f"{props.major}.{props.minor}", "sms": sms,
            "torch": torch.__version__, "cuda": torch.version.cuda, "triton_err": MK.TRITON_ERR, "args": vars(args)}
    try:
        import triton
        import vllm
        info["triton"], info["vllm"] = triton.__version__, vllm.__version__
    except Exception as e:  # noqa: BLE001
        info["import_err"] = repr(e)[:200]
    buf = torch.empty(512 * 1024 ** 2, device=dev, dtype=torch.uint8)
    dst = torch.empty_like(buf)
    for _ in range(3):
        dst.copy_(buf)
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(10):
        dst.copy_(buf)
    en.record()
    torch.cuda.synchronize()
    tbs = 2 * buf.numel() * 10 / (st.elapsed_time(en) * 1e-3) / 1e12
    info["copy_tbs"] = round(tbs, 3)
    del buf, dst
    emit(info)

    # ---- weights
    synthetic = args.synthetic
    w, emb = None, None
    if not synthetic:
        try:
            w, meta = load_draft(dev)
            emit({"kind": "weights", "draft": meta})
        except Exception as e:  # noqa: BLE001
            emit({"kind": "weights", "draft_error": repr(e)[:500]})
            synthetic = True
        try:
            emb, emeta = load_target_embedding(dev)
            emit({"kind": "weights", "target_embedding": emeta})
        except Exception as e:  # noqa: BLE001
            emit({"kind": "weights", "target_embedding_error": repr(e)[:300], "note": "synthetic embedding"})
    if emb is None:
        g = torch.Generator(device=dev).manual_seed(7)
        emb = (torch.randn(ARCH.vocab, ARCH.backbone, device=dev, generator=g) * 0.03).to(BF16)
    if w is None:
        w = REF.synthetic_weights(ARCH, seed=0, device=dev, emb=emb)
    w["emb"] = emb
    nrm = REF.normalizer_value(ARCH)
    dhq = HQP.DraftHeadQ(w["head"], "int4", k=32, suppress=ARCH.suppress)
    w["head_q"] = dhq.w                                    # one INT4 copy for the composition, mk and refs
    wq = REF.quantize_weights(w)
    K8.ensure_workspace(dev, [(lw[k][0].shape[0], lw[k][0].shape[1]) for lw in wq["layers"] for k in REF.LINEARS]
                        + [tuple(wq["pre"][0].shape), tuple(wq["post"][0].shape)])
    rope = REF.rope_caches(ARCH, max(ctxs) + 1, device=dev)
    emit({"kind": "setup", "synthetic": synthetic, "normalizer": nrm, "head_int4_bytes": dhq.nbytes(),
          "fp8_bytes": MK.weight_layout()["w_total"]})
    glue = dict(GLUE)
    glue_mode = "eager"
    if not args.eager_glue:
        try:
            glue = {k: torch.compile(f, dynamic=False, fullgraph=True) for k, f in GLUE.items()}
            glue_mode = "torch.compile"
        except Exception as e:  # noqa: BLE001
            emit({"kind": "note", "glue_compile_error": repr(e)[:300]})

    base_cfg = MK.MKConfig.parse(args.base_config)
    extra = [MK.MKConfig.parse(s) for s in args.configs.split(";") if s.strip()]
    mk_cache: dict = {}
    packed = MK.pack_weights(wq)                           # one packed FP8 draft shared by every config

    def get_mk(cfg):
        key = tuple(sorted(cfg.as_dict().items()))
        if key not in mk_cache:
            mk_cache[key] = MK.DraftMegakernel(wq, emb, cfg, normalizer=nrm, packed=packed)
        return mk_cache[key]

    def over_budget(what: str) -> bool:
        if time.time() - T0 > args.budget_s:
            emit({"kind": "skipped", "what": what, "reason": "budget"})
            return True
        return False

    for M in ms:
        for ctx in ctxs:
            if over_budget(f"M{M} ctx{ctx}"):
                continue
            lens = [max(1, ctx - 37 * r) for r in range(M)]
            kv = REF.make_kv(ARCH, lens, device=dev, k_std=args.k_std)
            seq = torch.tensor(lens, dtype=torch.int32, device=dev)
            pos = seq - 1
            fl_mk = MK.byte_floor(M, ctx, G=base_cfg.ctas or sms * base_cfg.ctas_per_sm, kc=base_cfg.kc, tbs=tbs)
            fl_comp = MK.byte_floor(M, ctx, G=sms, head_k=32, tbs=tbs)
            rec = {"kind": "timing", "M": M, "ctx": ctx, "lens": lens, "floor_us_mk": round(fl_mk["floor_us"], 1),
                   "floor_us_comp": round(fl_comp["floor_us"], 1), "floor_bytes_mk": fl_mk, "glue": glue_mode}
            gtok = torch.Generator(device=dev).manual_seed(100 + M * 10 + ctx)
            tok0 = torch.randint(0, ARCH.vocab - 4096, (M,), device=dev, generator=gtok)
            h0 = torch.randn(M, ARCH.backbone, device=dev, generator=gtok).to(BF16)

            # -------- composition
            comp = None
            if not args.no_compose:
                try:
                    comp = Composition(wq, dhq, emb, kv, rope, M, nrm, glue, max(lens), sms)
                    comp.pos.copy_(pos)
                    comp.seq.copy_(seq)
                    comp.tok.copy_(tok0)
                    comp.h_in.copy_(h0)
                    t1 = time.time()
                    comp.run()
                    sync("comp warmup")
                    rec["comp_warmup_s"] = round(time.time() - t1, 1)
                    rec["comp_us"] = round(graph_us(comp.run, 1, args.iters), 2)
                    rec["comp_us_loop"] = round(graph_us(comp.run, args.passes, max(4, args.iters // args.passes)), 2)
                except Exception as e:  # noqa: BLE001
                    rec["comp_error"] = repr(e)[:1500]
                    comp = None

            # -------- megakernel (default config)
            mk = None
            try:
                mt = tok0.clone()
                mh = h0.clone()
                dh = torch.empty(M, ARCH.hidden, dtype=BF16, device=dev)
                # first compile: if the prefetch inline asm is what fails, fall back (2 = per-line, then 0 = off)
                tries = [base_cfg] + [MK.MKConfig(**dict(base_cfg.as_dict(), prefetch=p))
                                      for p in (2, 0) if base_cfg.prefetch not in (p, 0) or p == 0]
                for i, cfg in enumerate(tries):
                    try:
                        mk = get_mk(cfg)
                        mk.prepare(M, kv, rope)
                        t1 = time.time()
                        mk.launch(mt, mh, pos, seq, dh)
                        sync(f"mk first launch M{M} ctx{ctx} prefetch={cfg.prefetch}", args.hang_s)
                        break
                    except Exception as e:  # noqa: BLE001
                        rec.setdefault("mk_compile_errors", []).append({"config": cfg.as_dict(),
                                                                        "error": repr(e)[:3000]})
                        if i == len(tries) - 1 or cfg.prefetch == 0:
                            raise
                if cfg is not base_cfg:
                    emit({"kind": "note", "base_config_switched_to": cfg.as_dict()})
                    base_cfg = cfg
                rec["mk_config"] = cfg.as_dict()
                rec["mk_compile_s"] = round(time.time() - t1, 1)
                rec["mk_info"] = mk.info()
                rec["mk_flags_first"] = mk.flags()
                mk.reset()

                def mk_run(mk=mk, mt=mt, mh=mh, dh=dh):
                    mk.launch(mt, mh, pos, seq, dh)

                rec["mk_us"] = round(graph_us(mk_run, 1, args.iters), 2)
                rec["mk_us_loop"] = round(graph_us(mk_run, args.passes, max(4, args.iters // args.passes)), 2)
                rec["mk_flags"] = mk.flags()
                mk.reset()
                if "comp_us" in rec:
                    rec["speedup"] = round(rec["comp_us"] / rec["mk_us"], 3)
                    rec["speedup_loop"] = round(rec["comp_us_loop"] / rec["mk_us_loop"], 3)
                rec["mk_vs_floor"] = round(rec["mk_us"] / rec["floor_us_mk"], 3)
            except Exception as e:  # noqa: BLE001
                rec["mk_error"] = repr(e)[:3000]
                mk = None
            emit(rec)

            # -------- variants and extra configs
            want_var = args.variants == "all" or (args.variants == "m1" and M == 1)
            var_cfgs = []
            if want_var and mk is not None:
                d0 = base_cfg.as_dict()
                var_cfgs += [("timing", MK.MKConfig(**dict(d0, timing=True))),
                             ("barriers_only", MK.MKConfig(**dict(d0, work=False)))]
            var_cfgs += [(f"cfg{i}", c) for i, c in enumerate(extra)]
            for name, cfg in var_cfgs:
                if over_budget(f"M{M} ctx{ctx} {name}"):
                    break
                vrec = {"kind": "variant", "M": M, "ctx": ctx, "name": name, "config": cfg.as_dict()}
                try:
                    vk = get_mk(cfg)
                    vk.prepare(M, kv, rope)
                    vt, vh = tok0.clone(), h0.clone()
                    vd = torch.empty(M, ARCH.hidden, dtype=BF16, device=dev)
                    t1 = time.time()
                    vk.launch(vt, vh, pos, seq, vd)
                    sync(f"variant {name} first launch", args.hang_s)
                    vrec["compile_s"] = round(time.time() - t1, 1)
                    vrec["info"] = vk.info()
                    if cfg.timing:
                        vk.reset()
                        for _ in range(3):
                            vk.launch(vt, vh, pos, seq, vd)
                        sync("timing launches")
                        vrec["phase_us"] = vk.phase_times_us()
                    vk.reset()
                    vrec["us"] = round(graph_us(lambda: vk.launch(vt, vh, pos, seq, vd), 1, args.iters), 2)
                    vrec["flags"] = vk.flags()
                    vk.reset()
                    if cfg.work and mk is not None:
                        # same inputs through base mk and this config: tokens / hidden must agree (deterministic)
                        bt, bh, bd = tok0.clone(), h0.clone(), torch.empty_like(vd)
                        mk.launch(bt, bh, pos, seq, bd)
                        vt.copy_(tok0)
                        vh.copy_(h0)
                        vk.launch(vt, vh, pos, seq, vd)
                        sync("variant compare")
                        vrec["same_token_as_base"] = bool(torch.equal(bt, vt))
                        vrec["dh_vs_base"] = REF.errs(vd, bd)
                except Exception as e:  # noqa: BLE001
                    vrec["error"] = repr(e)[:2000]
                emit(vrec)

            # -------- numerics + self-checks
            if over_budget(f"M{M} ctx{ctx} numerics") or args.eval_sets <= 0:
                continue
            nrec = {"kind": "numerics", "M": M, "ctx": ctx, "sets": args.eval_sets}
            try:
                E = args.eval_sets
                gg = torch.Generator(device=dev).manual_seed(1000 + M * 10 + ctx)
                toks = torch.randint(0, ARCH.vocab - 4096, (E, M), device=dev, generator=gg)
                hs = torch.randn(E, M, ARCH.backbone, device=dev, generator=gg).to(BF16)
                # batched reference: E x M rows sharing the KV / block tables of the M requests
                rows_kv = {}
                for typ in ("sliding", "full"):
                    k_, v_, bt = kv[typ]
                    rows_kv[typ] = (k_, v_, bt.repeat(E, 1))
                rseq, rpos = seq.repeat(E), pos.repeat(E)
                if not args.random_inputs:
                    warm = REF.draft_pass(w, toks.reshape(-1), hs.reshape(-1, ARCH.backbone), rpos, rseq, rows_kv,
                                          rope, ARCH, head="bf16", normalizer=nrm)
                    toks = warm["token"].reshape(E, M).contiguous()
                    hs = warm["bb"].reshape(E, M, ARCH.backbone).contiguous()
                    nrec["inputs"] = "chained"
                    nrec["h_in_rms"] = float(hs.float().pow(2).mean().sqrt())
                res = {k: [] for k in ("mk_dh", "mk_bb", "mk_tok", "c_dh", "c_bb", "c_tok")}
                for e in range(E):
                    if mk is not None:
                        mt, mh = toks[e].clone(), hs[e].clone()
                        md = torch.empty(M, ARCH.hidden, dtype=BF16, device=dev)
                        mk.launch(mt, mh, pos, seq, md)
                        res["mk_dh"].append(md)
                        res["mk_bb"].append(mh)
                        res["mk_tok"].append(mt)
                    if comp is not None:
                        comp.tok.copy_(toks[e])
                        comp.h_in.copy_(hs[e])
                        cd = comp.run().clone()
                        res["c_dh"].append(cd)
                        res["c_bb"].append(comp.h_in.clone())
                        res["c_tok"].append(comp.tok.clone())
                sync("numerics kernels", args.hang_s)
                if mk is not None:
                    nrec["mk_flags"] = mk.flags()
                    mk.reset()
                cat = {k: torch.cat(v, 0) for k, v in res.items() if v}
                ftok, fh = toks.reshape(-1), hs.reshape(-1, ARCH.backbone)
                rb = REF.draft_pass(w, ftok, fh, rpos, rseq, rows_kv, rope, ARCH, head="bf16", normalizer=nrm)
                rq = REF.draft_pass(wq, ftok, fh, rpos, rseq, rows_kv, rope, ARCH, head="none", normalizer=nrm)
                nrec["refq_tok_bf16head_vs_refbf16"] = float(
                    (REF.head_bf16(rq["dh"], w["head"], ARCH.suppress) == rb["token"]).float().mean())
                nrec["refq_patchhead_vs_refbf16"] = float(
                    (REF.head_patch_int4(rq["dh"], w["head"], w["head_q"], ARCH.suppress) == rb["token"]).float().mean())
                nrec["refq_mkhead_vs_refbf16"] = float(
                    (REF.head_megakernel(rq["dh"], w["head"], w["head_q"], ARCH.suppress, mk.G if mk else sms,
                                         base_cfg.kc, block_n=base_cfg.head_rows) == rb["token"]).float().mean())
                for pre, label in (("mk", "mk"), ("c", "comp")):
                    if f"{pre}_dh" not in cat:
                        continue
                    nrec[f"{label}_dh_vs_refq"] = REF.errs(cat[f"{pre}_dh"], rq["dh"])
                    nrec[f"{label}_bb_vs_refq"] = REF.errs(cat[f"{pre}_bb"], rq["bb"])
                    nrec[f"{label}_dh_vs_refbf16"] = REF.errs(cat[f"{pre}_dh"], rb["dh"])
                    nrec[f"{label}_bb_vs_refbf16"] = REF.errs(cat[f"{pre}_bb"], rb["bb"])
                    nrec[f"{label}_tok_vs_refbf16"] = float((cat[f"{pre}_tok"] == rb["token"]).float().mean())
                    if label == "mk":
                        twin = REF.head_megakernel(cat["mk_dh"], w["head"], w["head_q"], ARCH.suppress, mk.G,
                                                   base_cfg.kc, block_n=base_cfg.head_rows)
                    else:
                        twin = REF.head_patch_int4(cat["c_dh"], w["head"], w["head_q"], ARCH.suppress)
                    nrec[f"{label}_tok_vs_own_head_twin"] = float((cat[f"{pre}_tok"] == twin).float().mean())
                # diagnostics: where FP8 drift enters (per layer), how sharp the attention is, which linears matter
                nd = min(16, E * M)
                kvd = {t: (rows_kv[t][0], rows_kv[t][1], rows_kv[t][2][:nd]) for t in ("sliding", "full")}
                tb, tq = {}, {}
                db = REF.draft_pass(w, ftok[:nd], fh[:nd], rpos[:nd], rseq[:nd], kvd, rope, ARCH, head="none",
                                    normalizer=nrm, trace=tb)
                REF.draft_pass(wq, ftok[:nd], fh[:nd], rpos[:nd], rseq[:nd], kvd, rope, ARCH, head="none",
                               normalizer=nrm, trace=tq)
                diag = {"kind": "numerics_diag", "M": M, "ctx": ctx, "rows": nd,
                        "h_rms_per_layer": [round(float(x.float().pow(2).mean().sqrt()), 3) for x in tb["h"]],
                        "refq_vs_refbf16_h_rel_fro_per_layer": [round(REF.errs(a, b)["rel_fro"], 4)
                                                                for a, b in zip(tq["h"], tb["h"])],
                        "attn_pmax_per_layer": [round(x, 3) for x in tb["attn_pmax"]], "fp8_only_in": {}}
                for grp in ("pre", "post", "q", "o", "gu", "d"):
                    wm = dict(w)
                    if grp in ("pre", "post"):
                        wm[grp] = wq[grp]
                    else:
                        wm["layers"] = [dict(lw, **{grp: lq[grp]}) for lw, lq in zip(w["layers"], wq["layers"])]
                    dm = REF.draft_pass(wm, ftok[:nd], fh[:nd], rpos[:nd], rseq[:nd], kvd, rope, ARCH, head="none",
                                        normalizer=nrm)
                    diag["fp8_only_in"][grp] = round(REF.errs(dm["dh"], db["dh"])["rel_fro"], 4)
                emit(diag)
                if "mk_tok" in cat and "c_tok" in cat:
                    nrec["mk_tok_vs_comp"] = float((cat["mk_tok"] == cat["c_tok"]).float().mean())
                    nrec["mk_dh_vs_comp"] = REF.errs(cat["mk_dh"], cat["c_dh"])
                # self-checks: determinism and graph-of-N == N eager launches (counter self-reset)
                if mk is not None:
                    a_t, a_h, a_d = toks[0].clone(), hs[0].clone(), torch.empty(M, ARCH.hidden, dtype=BF16, device=dev)
                    b_t, b_h, b_d = toks[0].clone(), hs[0].clone(), torch.empty_like(a_d)
                    mk.launch(a_t, a_h, pos, seq, a_d)
                    mk.launch(b_t, b_h, pos, seq, b_d)
                    sync("determinism")
                    nrec["mk_deterministic"] = bool(torch.equal(a_t, b_t) and torch.equal(a_h, b_h)
                                                    and torch.equal(a_d, b_d))
                    e_t, e_h, e_d = toks[1 % E].clone(), hs[1 % E].clone(), torch.empty_like(a_d)
                    for _ in range(args.passes):
                        mk.launch(e_t, e_h, pos, seq, e_d)
                    g_t, g_h, g_d = toks[1 % E].clone(), hs[1 % E].clone(), torch.empty_like(a_d)
                    gr = torch.cuda.CUDAGraph()
                    mk.launch(g_t, g_h, pos, seq, g_d)       # warm (outside capture), then restore the inputs
                    sync("graph check warm")
                    g_t.copy_(toks[1 % E])
                    g_h.copy_(hs[1 % E])
                    with torch.cuda.graph(gr):
                        for _ in range(args.passes):
                            mk.launch(g_t, g_h, pos, seq, g_d)
                    g_t.copy_(toks[1 % E])
                    g_h.copy_(hs[1 % E])
                    gr.replay()
                    sync("graph check replay", args.hang_s)
                    nrec["mk_graph_loop_equals_eager"] = bool(torch.equal(e_t, g_t) and torch.equal(e_h, g_h))
                    nrec["mk_flags_end"] = mk.flags()
                    mk.reset()
                    del gr
            except Exception as e:  # noqa: BLE001
                nrec["error"] = repr(e)[:2000]
            emit(nrec)
            del kv, comp
            torch.cuda.empty_cache()

    summary = {"kind": "summary", "points": [{k: r.get(k) for k in ("M", "ctx", "comp_us", "mk_us", "comp_us_loop",
                                                                     "mk_us_loop", "speedup", "floor_us_mk",
                                                                     "mk_vs_floor", "mk_error", "comp_error")}
                                             for r in ROWS if r.get("kind") == "timing"]}
    emit(summary)
    with open(OUT_DIR / "draft_megakernel_bench.json", "w", encoding="utf-8") as f:
        json.dump(ROWS, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
