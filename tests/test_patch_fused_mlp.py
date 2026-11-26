"""Image patch fused_mlp (D-136): anchors, idempotency, env gate, target selection, interleave (CPU only)."""

import pytest

from g4bench.images import VLLM_PATCHES, VLLM_PATCHES_EXP
from g4bench.metadata import ENV_ALLOWLIST
from g4bench.patches import apply as A
from g4bench.patches import fused_mlp as P

# Stand-in for vLLM v0.33.0 gemma4.py around Gemma4MLP (256-286); the anchored lines are verbatim.
UPSTREAM = '''\
import torch
from torch import nn


def get_act_and_mul_fn(name):
    return lambda gu: torch.nn.functional.gelu(gu[..., : gu.shape[-1] // 2], approximate="tanh") * gu[..., gu.shape[-1] // 2:]


class MergedColumnParallelLinear(nn.Module):
    def __init__(self, k, ns, bias=False, quant_config=None, prefix=""):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(sum(ns), k), requires_grad=False)

    def forward(self, x):
        return x @ self.weight.t(), None


RowParallelLinear = MergedColumnParallelLinear


class Gemma4MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_activation: str,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(hidden_size, [intermediate_size] * 2)
        self.down_proj = RowParallelLinear(intermediate_size, [hidden_size])
        self.act_fn = get_act_and_mul_fn(hidden_activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class Gemma4Router(nn.Module):
    pass
'''


def test_registered_and_idempotent():
    assert P.NAME in A.KNOWN and P.NAME in VLLM_PATCHES_EXP and P.NAME not in VLLM_PATCHES
    assert all(e in ENV_ALLOWLIST for e in P.ENVS)
    out, changed = P.patch_text(UPSTREAM, runtime_path="/x/fused_mlp.py")
    assert changed and out.count(P.MARKER) == 3 and "/x/fused_mlp.py" in out
    assert P.patch_text(out, runtime_path="/x/fused_mlp.py") == (out, False)
    compile(out, "gemma4.py", "exec")
    with pytest.raises(P.PatchError):
        P.patch_text(UPSTREAM.replace("x = self.act_fn(gate_up)", "x = self.act(gate_up)"))


def test_unset_env_is_upstream(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.delenv(P.ENV, raising=False)
    out, _ = P.patch_text(UPSTREAM, runtime_path="/nonexistent/fused_mlp.py")
    ns: dict = {}
    exec(compile(out, "gemma4.py", "exec"), ns)
    ref: dict = {}
    exec(compile(UPSTREAM, "gemma4.py", "exec"), ref)
    torch.manual_seed(0)
    a = ns["Gemma4MLP"](8, 4, "gelu_pytorch_tanh", prefix="model.layers.0.mlp")
    torch.manual_seed(0)
    b = ref["Gemma4MLP"](8, 4, "gelu_pytorch_tanh", prefix="model.layers.0.mlp")
    assert a._g4_fmlp is False
    x = torch.randn(3, 8)
    assert torch.equal(a(x), b(x))


def test_target_selection():
    assert P.target_layer("model.layers.3.mlp", None, "gelu_pytorch_tanh")
    assert P.target_layer("language_model.model.layers.47.mlp", None, "gelu_pytorch_tanh")
    assert not P.target_layer("draft_model.model.layers.0.mlp", None, "gelu_pytorch_tanh")
    assert not P.target_layer("model.layers.3.mlp", object(), "gelu_pytorch_tanh")
    assert not P.target_layer("model.layers.3.mlp", None, "silu")


def test_tile_and_min_m(monkeypatch):
    monkeypatch.delenv(P.ENV_TILE, raising=False)
    assert P.tile_for(858) == "t128x128x64" and P.tile_for(8192) == "t128x256x64"
    monkeypatch.setenv(P.ENV_TILE, "t128x256x64")
    assert P.tile_for(858) == "t128x256x64"
    monkeypatch.setenv(P.ENV_TILE, "bogus")
    with pytest.raises(ValueError):
        P.tile_for(858)
    monkeypatch.setattr(P, "_MIN_M", None)
    monkeypatch.setenv(P.ENV_MIN_M, "1024")
    assert P.min_m() == 1024
    monkeypatch.setattr(P, "_MIN_M", None)
    monkeypatch.delenv(P.ENV_MIN_M)
    assert P.min_m() == P.DEFAULT_MIN_M


def test_small_band(monkeypatch):
    monkeypatch.setattr(P, "_SMALL", False)
    monkeypatch.delenv(P.ENV_SMALL, raising=False)
    assert P.small_band() is None and not P.in_small_band(176)
    monkeypatch.setattr(P, "_SMALL", False)
    monkeypatch.setenv(P.ENV_SMALL, "72-192")
    assert P.small_band() == (72, 192)
    assert P.in_small_band(72) and P.in_small_band(176) and P.in_small_band(192)
    assert not P.in_small_band(71) and not P.in_small_band(193) and not P.in_small_band(320)
    for bad in ("192-72", "x", "0-10", "100"):
        monkeypatch.setattr(P, "_SMALL", False)
        monkeypatch.setenv(P.ENV_SMALL, bad)
        assert P.small_band() is None
    assert P.SMALL_TILE in P.SMALL_TILES and P.SMALL_TILE not in P.TILES


def test_interleave_in_place():
    torch = pytest.importorskip("torch")
    if P.torch is None:
        pytest.skip("runtime imports skipped")
    w = torch.arange(6 * 2, dtype=torch.float32).reshape(6, 2)   # gate rows 0-2, up rows 3-5
    ref = w.clone()
    ptr = w.data_ptr()
    P.interleave_(w)
    assert w.data_ptr() == ptr
    assert torch.equal(w[0::2], ref[:3]) and torch.equal(w[1::2], ref[3:])
    x = torch.randn(5, 2)
    gu = x @ w.t()
    assert torch.allclose(gu[:, 0::2], x @ ref[:3].t()) and torch.allclose(gu[:, 1::2], x @ ref[3:].t())


def test_pp_flag(monkeypatch):
    """G4_FUSED_MLP_PP=1: rows >= BIG_TILE_M take the PP kernels; < 3072, forced tiles and the default are unchanged."""
    assert P.ENV_PP in P.ENVS and P.ENV_PP in ENV_ALLOWLIST
    monkeypatch.delenv(P.ENV_TILE, raising=False)
    monkeypatch.setattr(P, "_PP", None)
    monkeypatch.delenv(P.ENV_PP, raising=False)
    assert not P.pp_enabled()
    assert P.tile_for(4096) == "t128x256x64" and P.tile_for(8704) == "t128x256x64" and P.tile_for(2048) == "t128x128x64"
    monkeypatch.setattr(P, "_PP", None)
    monkeypatch.setenv(P.ENV_PP, "1")
    assert P.pp_enabled()
    assert P.tile_for(4096) == "pp_t256x128x64" and P.tile_for(8704) == "pp_t256x128x64"
    assert P.tile_for(3072) == "pp_t256x128x64" and P.tile_for(3200) == "pp_t128x256x64_a2x4"
    assert P.tile_for(7234) == "pp_t128x256x64_a2x4" and P.tile_for(7300) == "pp_t256x128x64"
    assert P.tile_for(3071) == "t128x128x64" and P.tile_for(2048) == "t128x128x64"
    monkeypatch.setenv(P.ENV_TILE, "t128x256x64")
    assert P.tile_for(8704) == "t128x256x64"
    assert set(P.PP_TILES) == {"pp_t256x128x64", "pp_t128x256x64_a2x4"} and not set(P.PP_TILES) & set(P.TILES)
    assert all("cluster_n" not in kw for kw in P.PP_TILES.values())
    monkeypatch.setattr(P, "_PP", None)
