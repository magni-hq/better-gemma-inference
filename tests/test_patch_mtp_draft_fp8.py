"""Image patch mtp_draft_fp8 (src/g4bench/patches): anchors, idempotency, coexistence with mtp_draft_head_q, env/class
guard, wiring, config, and the FP8 quantize/dequantize + layer-conversion math on CPU (torch tests skip without torch;
no CUDA needed). Also the W8A16 backend's CPU-checkable parts: env mode, kernel-file lookup, the kernel module's
launch plan (split-K / grid / workspace), its fp32 reference, and the custom op's fake impl."""
import ast
import collections.abc
import os
import pathlib
import subprocess
import sys
import types

import pytest

from g4bench.config import EngineConfig
from g4bench.images import VLLM_PATCHES, VLLM_PATCHES_EXP
from g4bench.metadata import ENV_ALLOWLIST
from g4bench.paths import REPO
from g4bench.patches import apply as A
from g4bench.patches import mtp_draft_fp8 as P
from g4bench.patches import mtp_draft_head_q as DHQ

PATCH_DIR = REPO / "src" / "g4bench" / "patches"
CONFIG, BASE = "vllm-0.33.0-v2-lead-dfp8", "vllm-0.33.0-v2-lead"
CONFIG_W8 = "vllm-0.33.0-v2-lead-dw8"
KERNEL_PATH = (REPO / "kernels" / "w8a16_gemv.py").resolve()
RUNTIME_MOD = f"g4patch_runtime_{P.NAME}"

# Runnable reduction of vLLM v0.33.0 vllm/model_executor/models/gemma4_mtp.py. Verbatim: line 58 (``logger = ...``),
# 438-440 (``@support_torch_compile class Gemma4MTP``), get_top_tokens 579-588 and load_weights 590-600, i.e. the
# anchors of this patch AND of mtp_draft_head_q; the rest is stubbed. Set G4_VLLM_GEMMA4_MTP=<path to the pinned
# upstream file> to also run the anchor tests against the real 600-line file.
EXCERPT = '''\
logger = init_logger(__name__)


def support_torch_compile(cls):
    return cls


@support_torch_compile
class Gemma4MTP(nn.Module):
    """Gemma4 Multi-Token Prediction model for speculative decoding."""

    hf_to_vllm_mapper = "mapper"

    def __init__(self, suppress_token_ids=None, masked_embedding=None):
        self._suppress_token_ids = suppress_token_ids
        self.masked_embedding = masked_embedding
        self._suppress_idx = None

    def parameters(self):
        return iter([types.SimpleNamespace(device="cpu")])

    def _get_full_lm_head_weight(self):
        return "W"

    def get_top_tokens(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Sparse argmax via centroids masking. Returns token IDs directly."""
        assert self.masked_embedding is not None
        return self.masked_embedding.get_top_tokens(
            hidden_states,
            self._get_full_lm_head_weight(),
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        self._stable_full_lm_head_weight = None
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        if self._suppress_token_ids:
            self._suppress_idx = torch.tensor(
                self._suppress_token_ids,
                dtype=torch.long,
                device=next(self.parameters()).device,
            )
        return loaded
'''


def _upstream() -> str:
    p = os.environ.get("G4_VLLM_GEMMA4_MTP")
    return pathlib.Path(p).read_text(encoding="utf-8") if p else EXCERPT


class _Loader:
    def __init__(self, model):
        self.model = model

    def load_weights(self, weights, mapper=None):
        assert mapper == "mapper"
        self.model.loaded_before_hook = True
        return {name for name, _ in weights}


def _ns(src: str) -> dict:
    fake_torch = types.SimpleNamespace(Tensor=object, long="long", tensor=lambda x, **kw: ("idx", tuple(x)))
    ns: dict = {"nn": types.SimpleNamespace(Module=object), "torch": fake_torch, "types": types,
                "Iterable": collections.abc.Iterable, "AutoWeightsLoader": _Loader,
                "init_logger": lambda name: types.SimpleNamespace(name=name)}
    exec(compile(src, "gemma4_mtp", "exec"), ns)
    return ns


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(P.ENV, raising=False)
    monkeypatch.delenv(DHQ.ENV_FORMAT, raising=False)
    monkeypatch.delitem(sys.modules, RUNTIME_MOD, raising=False)


# ------------------------------------------------------------------------------------------------- text patch
def test_applies_exactly_once_and_is_idempotent():
    src = _upstream()
    out, changed = P.patch_text(src)
    assert changed and out != src
    for _, new in P.edits():
        assert out.count(new) == 1
    assert out.count(P.MARKER) == 2
    assert f"_G4_DFP8_RUNTIME = {P.RUNTIME_PATH!r}" in out
    ast.parse(out)
    compile(out, "patched", "exec")
    again, changed2 = P.patch_text(out)
    assert again == out and not changed2
    back = out  # only insertions: undoing each replacement gives back the upstream file byte for byte
    for anchor, new in P.edits():
        back = back.replace(new, anchor)
    assert back == src


def test_refuses_missing_or_duplicated_anchor():
    with pytest.raises(P.PatchError, match="0 times"):
        P.patch_text(EXCERPT.replace("logger = init_logger(__name__)\n", "logger = None\n"))
    with pytest.raises(P.PatchError, match="0 times"):
        P.patch_text(EXCERPT.replace("mapper=self.hf_to_vllm_mapper)", "mapper=None)"))
    with pytest.raises(P.PatchError, match="2 times"):
        P.patch_text(EXCERPT + "\n\nclass X:\n    def f(self):\n" + P.LOAD_ANCHOR)
    out, _ = P.patch_text(EXCERPT)
    with pytest.raises(P.PatchError, match="marker"):  # marker present but a patched block was edited away
        P.patch_text(out.replace(f"        self._g4_dfp8 = _g4_dfp8_apply(self)  {P.MARKER}\n", f"        {P.MARKER}\n"))
    with pytest.raises(P.PatchError, match="marker"):  # applied from a different runtime location
        P.patch_text(out, runtime_path="/elsewhere/mtp_draft_fp8.py")


@pytest.mark.parametrize("order", ["fp8_first", "dhq_first"])
def test_coexists_with_mtp_draft_head_q_in_either_order(order):
    src = _upstream()
    first, second = (P, DHQ) if order == "fp8_first" else (DHQ, P)
    out = second.patch_text(first.patch_text(src)[0])[0]
    assert P.patch_text(out) == (out, False) and DHQ.patch_text(out) == (out, False)
    assert out.count(P.MARKER) == 2 and out.count(DHQ.MARKER) == 3
    compile(out, "both", "exec")


def test_apply_script_patches_a_package_tree(tmp_path):
    pkg = tmp_path / "vllm"
    f = pkg / P.RELPATH
    f.parent.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    f.write_text(EXCERPT, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    cmd = [sys.executable, str(PATCH_DIR / "apply.py"), DHQ.NAME, P.NAME]  # the order the lead config lists them
    r = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    text = f.read_text(encoding="utf-8")
    assert r.stdout.count("patched") == 2 and P.MARKER in text and DHQ.MARKER in text
    assert repr(str((PATCH_DIR / f"{P.NAME}.py").resolve())) in text
    r2 = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r2.returncode == 0 and r2.stdout.count("already applied") == 2
    f.write_text("nothing to anchor\n", encoding="utf-8")
    r3 = subprocess.run([sys.executable, str(PATCH_DIR / "apply.py"), P.NAME], cwd=tmp_path, env=env,
                        capture_output=True, text=True)
    assert r3.returncode != 0 and "FAILED" in r3.stderr


def test_registered():
    assert P.NAME in A.KNOWN
    assert P.NAME in VLLM_PATCHES_EXP and P.NAME not in VLLM_PATCHES
    assert P.ENV in ENV_ALLOWLIST


# ------------------------------------------------------------------------------------------- guard and wiring
def _patched_ns(runtime_path: str = P.RUNTIME_PATH) -> dict:
    return _ns(P.patch_text(EXCERPT, runtime_path=runtime_path)[0])


@pytest.mark.parametrize("value", [None, "", "0", "false", "fp8", "2"])
def test_inactive_without_env_is_upstream(monkeypatch, value):
    if value is not None:
        monkeypatch.setenv(P.ENV, value)
    ns = _patched_ns(runtime_path="/nonexistent/never_imported.py")  # importing it would raise
    m = ns["Gemma4MTP"](suppress_token_ids=[258883, 258882])
    assert m.load_weights([("a", 1)]) == {"a"}
    assert m._g4_dfp8 is None and m._suppress_idx == ("idx", (258883, 258882))
    assert RUNTIME_MOD not in sys.modules


@pytest.mark.parametrize("value", ["1", "true", " ON "])
def test_env_routes_load_through_runtime_after_weights(monkeypatch, value):
    monkeypatch.setenv(P.ENV, value)
    seen = []

    def build_for(model):
        seen.append((model, getattr(model, "loaded_before_hook", False), model._suppress_idx))
        return {"converted": ["x"]}

    monkeypatch.setitem(sys.modules, RUNTIME_MOD, types.SimpleNamespace(build_for=build_for))
    m = _patched_ns()["Gemma4MTP"](suppress_token_ids=[258883])
    assert m.load_weights([("a", 1)]) == {"a"}
    # Called once, right after the checkpoint load and before the rest of upstream's load_weights body.
    assert seen == [(m, True, None)] and m._g4_dfp8 == {"converted": ["x"]}
    assert m._suppress_idx == ("idx", (258883,))


def test_env_loads_this_file_as_runtime(monkeypatch):
    monkeypatch.setenv(P.ENV, "1")
    ns = _patched_ns()
    other = type("EagleModel", (), {})()  # class guard: only Gemma4MTP is converted
    assert ns["_g4_dfp8_apply"](other) is None
    rt = sys.modules[RUNTIME_MOD]
    assert rt.__file__ == P.RUNTIME_PATH and rt.NAME == P.NAME


@pytest.mark.parametrize("modname", ["x", f"g4patch_{P.NAME}"])
def test_module_loads_without_torch_and_apply_never_imports_it(modname):
    code = ("import sys, importlib.util as u; "
            + ("sys.modules['torch'] = None; " if modname == "x" else "")
            + f"s = u.spec_from_file_location({modname!r}, {P.RUNTIME_PATH!r}); m = u.module_from_spec(s); "
            "s.loader.exec_module(m); assert m.torch is None; "
            "assert 'torch' not in sys.modules or sys.modules['torch'] is None; print(m.patch_text.__name__)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and "patch_text" in r.stdout, r.stderr


def test_env_parsing():
    assert not P.requested({}) and not P.requested({P.ENV: "0"}) and not P.requested({P.ENV: "fp8"})
    assert P.requested({P.ENV: "1"}) and P.requested({P.ENV: "True"})
    assert P.mode({}) is None and P.mode({P.ENV: "w8a"}) is None and P.mode({P.ENV: "w8a16x"}) is None
    assert P.mode({P.ENV: "1"}) == "fp8" and P.mode({P.ENV: " on "}) == "fp8"
    assert P.mode({P.ENV: "w8a16"}) == "w8a16" and P.mode({P.ENV: " W8A16 "}) == "w8a16"
    assert P.requested({P.ENV: "w8a16"})


def test_w8a16_env_routes_through_runtime(monkeypatch):
    monkeypatch.setenv(P.ENV, "w8a16")
    seen = []
    monkeypatch.setitem(sys.modules, RUNTIME_MOD, types.SimpleNamespace(build_for=lambda m: seen.append(m) or "ok"))
    m = _patched_ns()["Gemma4MTP"]()
    m.load_weights([("a", 1)])
    assert seen == [m] and m._g4_dfp8 == "ok"


def test_engine_config_dw8_is_dfp8_with_w8a16():
    e, d = EngineConfig.load(CONFIG_W8), EngineConfig.load(CONFIG)
    assert e.raw["image_patches"] == d.raw["image_patches"]
    assert e.env == {**d.env, P.ENV: "w8a16"} and e.env["VLLM_DISABLE_COMPILE_CACHE"] == "1"
    assert e.args == d.args and P.mode(e.env) == "w8a16"
    assert e.raw["name"] == CONFIG_W8 and e.raw["role"] == "variant" and e.raw["admissibility"] == "b"
    assert e.raw["experiment"] != d.raw["experiment"]


# ------------------------------------------------------------------------------------- W8A16 kernel module (CPU)
def _kmod():
    import importlib.util

    spec = importlib.util.spec_from_file_location("w8a16_gemv_cpu_test", KERNEL_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DRAFT_SHAPES = [(1024, 7680), (3840, 1024), (4096, 1024), (8192, 1024), (1024, 4096), (1024, 8192), (16384, 1024)]


def test_kernel_file_found_from_repo_and_image_paths():
    paths = P.kernel_paths()
    assert str(KERNEL_PATH) in paths and P.KERNEL_REMOTE in paths
    assert P.KERNEL_REMOTE == "/repo/kernels/w8a16_gemv.py" and KERNEL_PATH.is_file()


def test_kernel_paths_image_layout():
    # In the image this file runs from /opt/g4patches: the repo mount is the fallback.
    paths = P.kernel_paths("/opt/g4patches/mtp_draft_fp8.py")
    assert paths[-1] == "/repo/kernels/w8a16_gemv.py" and len(paths) == len(set(paths))


def test_w8a16_plan_covers_every_k_block_and_fills_the_gpu():
    K8 = _kmod()
    assert [K8.config_for(m) for m in (1, 2, 16, 17, 32, 33, 64, 512)] == \
        ["gemv_m1", "dot_m16", "dot_m16", "dot_m32", "dot_m32", "dot_m64", "dot_m64", "dot_m64"]
    for n, k in DRAFT_SHAPES:
        for m in (1, 2, 4, 7, 8, 16, 32, 33, 64, 65, 100, 512):
            p = K8.plan(m, n, k, 188)
            bk, split, kbps = p["BLOCK_K"], p["split"], p["kb_per_split"]
            nkb = k // bk
            assert k % bk == 0 and 1 <= split <= K8.MAX_SPLIT
            assert (split - 1) * kbps < nkb <= split * kbps  # every split has >= 1 K block, all blocks covered
            n_tiles, gs, m_tiles = p["grid"]
            assert gs == split and n_tiles * p["BLOCK_N"] >= n and m_tiles * p["BLOCK_M"] >= m
            if m > K8.SPLIT_MAX_M:
                assert split == 1 and p["ws_elems"] == 0
            if split > 1:
                assert m_tiles == 1 and p["ws_elems"] == split * m * n and p["tiles"] == n_tiles
                assert split <= max(1, k // (K8.PARTIAL_DIV * m))
            if m == 1:  # M = 1 must still occupy every SM
                assert n_tiles * split >= 188, (n, k, p)
    # Pure function of the shape: the CUDA-graph launch grid never changes for a given (M, N, K).
    assert K8.plan(5, 1024, 8192, 188) == K8.plan(5, 1024, 8192, 188)
    ws, cnt = K8.workspace_need(DRAFT_SHAPES, 188)
    assert 0 < ws * 4 <= 32 * 2 ** 20 and cnt > 0  # small fp32 workspace


def test_w8a16_block_k_falls_back_for_odd_k():
    K8 = _kmod()
    assert K8.plan(1, 64, 7680, 188)["BLOCK_K"] == 256
    assert K8.plan(1, 64, 48, 188)["BLOCK_K"] == 16
    with pytest.raises(ValueError):
        K8.plan(1, 64, 40, 188)


def test_w8a16_reference_matches_patch_math():
    t = _torch()
    K8 = _kmod()
    W, g = _w()
    q, s = P.quantize_weight(W)
    x = t.randn(5, 512, generator=g).to(t.bfloat16)
    a = K8.reference(x, q, s)
    b = P.w8a16_ref(x, q.t(), s, t.bfloat16)
    assert a.shape == (5, 256) and a.dtype == t.bfloat16 and t.equal(a, b)
    # Weight-only: no activation quant, so closer to the BF16 layer than the FP8xFP8 reference.
    ref = t.nn.functional.linear(x.float(), W.float())
    e_w8 = float((b.float() - ref).norm() / ref.norm())
    e_fp8 = float((P.fp8_linear(x, q.t(), s, None, "reference", t.bfloat16).float() - ref).norm() / ref.norm())
    assert e_w8 < 0.04 and e_w8 <= e_fp8 + 1e-3


def test_w8a16_custom_op_fake_impl_shape():
    t = _torch()
    K8 = _kmod()
    x = t.empty(7, 1024, dtype=t.bfloat16, device="meta")
    q = t.empty(4096, 1024, dtype=t.float8_e4m3fn, device="meta")
    s = t.empty(4096, 1, dtype=t.float32, device="meta")
    y = K8.fake_linear(x, q, s)
    assert y.shape == (7, 4096) and y.dtype == t.bfloat16 and y.device.type == "meta"
    op = K8.get_op()
    assert K8.get_op() is op  # registered once
    y2 = op(x, q, s)  # meta dispatch -> the fake impl (no kernel)
    assert y2.shape == (7, 4096) and y2.dtype == t.bfloat16
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        fy = op(t.empty(33, 1024, dtype=t.bfloat16), t.empty(1024, 1024, dtype=t.float8_e4m3fn),
                t.empty(1024, 1, dtype=t.float32))
        assert fy.shape == (33, 1024) and fy.dtype == t.bfloat16
    # A second load of the file under another module name reuses the registration instead of failing.
    assert _kmod().get_op() is not None


def test_w8a16_launch_without_triton_or_workspace_fails_loud():
    t = _torch()
    K8 = _kmod()
    x = t.zeros(2, 64, dtype=t.bfloat16)
    q = t.zeros(32, 64, dtype=t.float8_e4m3fn)
    with pytest.raises((RuntimeError, ValueError)):
        K8.launch(x, q, t.ones(32))


def test_w8a16_convert_fake_draft_on_cpu(monkeypatch):
    t = _torch()
    model = _fake_draft()
    names = [n for n, _ in P.target_layers(model)]
    keep = dict(model.named_modules())
    before = {n: keep[n].weight.detach().clone() for n in names}
    monkeypatch.setenv(P.ENV, "w8a16")
    summary = P.build_for(model)
    assert summary["mode"] == "w8a16" and summary["backend"] == "w8a16_reference"
    assert len(summary["converted"]) == 13 and "w8a16_workspace" not in summary  # CPU: no kernel, no workspace
    g = t.Generator().manual_seed(4)
    for n, w in before.items():
        if n == "model.post_projection":
            continue
        mod = keep[n]
        assert mod.weight.dtype == t.float8_e4m3fn and mod.quant_method.backend == "w8a16_reference"
        assert mod.weight.t().is_contiguous()  # the kernel's [N, K] row-major operand is a free view
        x = t.randn(3, w.shape[1], generator=g).to(t.bfloat16)
        y = mod(x)
        ref = t.nn.functional.linear(x.float(), w.float())
        assert y.dtype == t.bfloat16 and float((y.float() - ref).norm() / ref.norm()) < 0.05, n


def test_w8a16_check_layer_rows_and_tolerance():
    t = _torch()
    W, _ = _w()
    q, s = P.quantize_weight(W)
    ok, detail = P.check_layer("w8a16_reference", W, q, s)
    assert ok, detail
    assert set(P.CHECK_ROWS) <= set(P.W8A16_CHECK_ROWS) and max(P.W8A16_CHECK_ROWS) > 64
    ok, detail = P.check_layer("w8a16_reference", W, q, s * 2)  # a scale bug: 2x output
    assert not ok and "vs bf16" in detail
    assert P.candidate_backends(t.device("cpu"), mode="w8a16") == ["w8a16_reference"]
    with pytest.raises(RuntimeError, match="no FP8 backend"):
        P.convert(_fake_draft(), backends=["bogus"], mode="w8a16")


# --------------------------------------------------------------------------------------------------- config
def test_engine_config_is_lead_plus_patch():
    e, base = EngineConfig.load(CONFIG), EngineConfig.load(BASE)
    assert e.raw["image_patches"] == base.raw["image_patches"] + [P.NAME]
    assert all(p in A.KNOWN for p in e.raw["image_patches"])
    assert e.env == {**base.env, P.ENV: "1", "VLLM_DISABLE_COMPILE_CACHE": "1"}  # D-087: stale AOT draft graph
    assert e.args == base.args
    assert e.raw["role"] == "variant" and e.raw["admissibility"] == "b" and e.raw["name"] == CONFIG


# ---------------------------------------------------------------------------------------------- torch (CPU)
def _torch():
    return pytest.importorskip("torch")


def _w(N=256, K=512, seed=0, scale=0.02):
    t = _torch()
    g = t.Generator().manual_seed(seed)
    W = t.randn(N, K, generator=g) * scale
    W[:, :7] *= 20  # outliers so per-channel scales matter
    W[3] = 0.0      # an all-zero channel must not divide by zero
    return W.to(t.bfloat16), g


def test_quantize_weight_roundtrip_error_bound():
    t = _torch()
    W, _ = _w()
    q, s = P.quantize_weight(W, chunk_rows=48)  # several chunks
    assert q.dtype == t.float8_e4m3fn and q.shape == W.shape and s.shape == (256, 1) and s.dtype == t.float32
    deq = P.dequantize_weight(q, s)
    Wf = W.float()
    assert t.isfinite(deq).all() and t.equal(deq[3], t.zeros(512))
    # e4m3: 3 mantissa bits -> |rounding error| <= 2^-4 relative (normals); subnormal step 2^-9 * scale.
    err = (deq - Wf).abs()
    assert (err <= Wf.abs() * 2.0 ** -4 + s * 2.0 ** -10 + 1e-12).all()
    rel = float((deq - Wf).norm() / Wf.norm())
    assert rel < 0.04, rel
    # The channel's amax maps to +-448 exactly, so each row's largest |w| round-trips (up to fp32 scale rounding).
    i = Wf.abs().argmax(1)
    rows = t.arange(256)
    assert t.allclose(deq[rows, i], Wf[rows, i], rtol=1e-6, atol=0)


def test_quantize_act_per_token():
    t = _torch()
    g = t.Generator().manual_seed(1)
    x = (t.randn(9, 512, generator=g) * t.logspace(-2, 2, 9)[:, None]).to(t.bfloat16)
    xq, xs = P.quantize_act(x)
    assert xq.dtype == t.float8_e4m3fn and xs.shape == (9, 1)
    back = xq.float() * xs
    assert float((back - x.float()).norm() / x.float().norm()) < 0.04
    assert t.allclose(xs.squeeze(1), x.float().abs().amax(1) / 448.0)


def test_reference_fp8_linear_matches_bf16_linear():
    t = _torch()
    W, g = _w()
    q, s = P.quantize_weight(W)
    x = t.randn(2, 5, 512, generator=g).to(t.bfloat16)
    bias = (t.randn(256, generator=g) * 0.1).to(t.bfloat16)
    y = P.fp8_linear(x, q.t(), s, bias, "reference", t.bfloat16)
    ref = t.nn.functional.linear(x.float(), W.float(), bias.float())
    assert y.shape == (2, 5, 256) and y.dtype == t.bfloat16
    assert float((y.float() - ref).norm() / ref.norm()) < 0.06
    with pytest.raises(ValueError):
        P.fp8_linear(x, q.t(), s, None, "bogus", t.bfloat16)


class UnquantizedLinearMethod:  # name-matched like vLLM's class
    def apply(self, layer, x, bias=None):
        import torch

        return torch.nn.functional.linear(x, layer.weight, bias)


def _fake_draft():
    t = _torch()
    g = t.Generator().manual_seed(2)

    class Lin(t.nn.Module):
        def __init__(self, n, k):
            super().__init__()
            self.weight = t.nn.Parameter((t.randn(n, k, generator=g) * 0.03).to(t.bfloat16), requires_grad=False)
            self.quant_method = UnquantizedLinearMethod()

        def forward(self, x):
            return self.quant_method.apply(self, x)

    def layer(q):
        m = t.nn.Module()
        m.self_attn = t.nn.Module()
        m.self_attn.q_proj, m.self_attn.o_proj = Lin(q, 64), Lin(64, q)
        m.mlp = t.nn.Module()
        m.mlp.gate_up_proj, m.mlp.down_proj = Lin(256, 64), Lin(64, 128)
        m.norm = t.nn.LayerNorm(64)  # not a linear: untouched
        return m

    model = type("Gemma4MTP", (t.nn.Module,), {})()
    model.model = t.nn.Module()
    model.model.embed_tokens = Lin(512, 64)      # skipped by name
    model.model.pre_projection = Lin(64, 192)
    model.model.post_projection = Lin(1000, 64)  # N % 16 != 0 -> stays BF16
    model.model.layers = t.nn.ModuleList([layer(128), layer(128), layer(256)])
    model.lm_head = Lin(512, 64)                 # outside model.model: never walked
    return model


def test_convert_fake_draft_on_cpu(monkeypatch):
    t = _torch()
    model = _fake_draft()
    names = [n for n, _ in P.target_layers(model)]
    assert "model.embed_tokens" not in names and "lm_head" not in names and len(names) == 14
    keep = {n: m for n, m in model.named_modules()}
    before = {n: (keep[n].weight.detach().clone(), keep[n]) for n in names}
    g = t.Generator().manual_seed(3)
    xs = {n: t.randn(3, w.shape[1], generator=g).to(t.bfloat16) for n, (w, _) in before.items()}
    head_w, emb_w = model.lm_head.weight, model.model.embed_tokens.weight

    monkeypatch.setenv(P.ENV, "1")
    summary = P.build_for(model)
    assert summary["backend"] == "reference"
    conv = dict(summary["converted"])
    assert len(conv) == 13 and [n for n, _ in summary["kept"]] == ["model.post_projection"]
    assert summary["bytes_after"] < 0.55 * summary["bytes_before"]
    assert model.lm_head.weight is head_w and model.model.embed_tokens.weight is emb_w
    assert isinstance(model.lm_head.quant_method, UnquantizedLinearMethod)
    assert model.model.post_projection.weight.dtype == t.bfloat16
    for n, (w, mod) in before.items():
        if n == "model.post_projection":
            continue
        assert conv[n] == tuple(w.shape)
        assert mod.weight.dtype == t.float8_e4m3fn and mod.weight.shape == (w.shape[1], w.shape[0])
        assert not mod.weight.requires_grad and mod.g4_weight_scale.shape == (w.shape[0], 1)
        assert isinstance(mod.quant_method, P.G4Fp8LinearMethod)
        y = mod(xs[n])  # LinearBase-style forward: quant_method.apply(layer, x, bias)
        ref = t.nn.functional.linear(xs[n].float(), w.float())
        assert y.dtype == t.bfloat16 and float((y.float() - ref).norm() / ref.norm()) < 0.06, n
    # Nothing left to convert on a second call; the parameter list still holds every converted weight.
    assert P.convert(model)["converted"] == []
    assert sum(p.dtype == t.float8_e4m3fn for p in model.parameters()) == 13


def test_build_for_guards(monkeypatch):
    _torch()
    assert P.build_for(_fake_draft()) is None  # env unset
    monkeypatch.setenv(P.ENV, "1")
    for name in ("DeepSeekMTP", "EagleLlamaForCausalLM", "Gemma4MTPSubclass"):
        assert P.build_for(type(name, (), {})()) is None
    empty = type("Gemma4MTP", (), {})()
    with pytest.raises(RuntimeError, match="no draft linear"):
        P.build_for(empty)


def test_broken_backend_is_rejected_and_no_backend_raises():
    t = _torch()
    W, _ = _w()
    q, s = P.quantize_weight(W)
    assert P.check_layer("reference", W, q, s)[0]
    ok, detail = P.check_layer("reference", W, q, s * 2)  # a scale-layout bug: 2x output
    assert not ok and "vs bf16" in detail
    ok, detail = P.check_layer("bogus", W, q, s)
    assert not ok and "ValueError" in detail
    with pytest.raises(RuntimeError, match="no FP8 backend"):
        P.convert(_fake_draft(), backends=["bogus"])
    assert P.candidate_backends(t.device("cpu")) == ["reference"]
