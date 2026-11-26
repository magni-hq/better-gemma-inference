"""Prefill tile flags: G4_FUSED_MLP_MT (fused gate_up tile table) and G4_PREFILL_DENSE (dense CuTe qkv / o / down),
CPU only: env gates, tables, tile choice, target selection, attach / install plumbing with stand-ins."""

import pytest

from g4bench.metadata import ENV_ALLOWLIST
from g4bench.patches import fused_mlp as P
from g4bench.patches import prefill_dense as D


def test_envs_registered():
    for e in (P.ENV_MT, P.ENV_DENSE) + D.ENVS:
        assert e in ENV_ALLOWLIST
    assert P.ENV_MT in P.ENVS and P.ENV_DENSE in P.ENVS and P.ENV_DENSE == D.ENV


def test_mt_default_off_and_table(monkeypatch):
    monkeypatch.delenv(P.ENV_TILE, raising=False)
    monkeypatch.setattr(P, "_PP", None)
    monkeypatch.delenv(P.ENV_PP, raising=False)
    monkeypatch.setattr(P, "_MT", None)
    monkeypatch.delenv(P.ENV_MT, raising=False)
    assert not P.mt_enabled()
    assert all(P.tile_for(m) == "t128x128x64" for m in (768, 858, 1024, 1712, 2048, 3071))
    monkeypatch.setattr(P, "_MT", None)
    monkeypatch.setenv(P.ENV_MT, "1")
    assert P.mt_enabled()
    known = set(P.TILES) | set(P.MT_TILES) | set(P.PP_TILES)
    last = 0
    for lo, hi, label in P.MT_TABLE:
        assert label in known and lo <= hi and lo > last and hi < P.BIG_TILE_M
        last = hi
        assert P.tile_for(lo) == label and P.tile_for(hi) == label
    assert P.tile_for(P.BIG_TILE_M) == "t128x256x64"   # >= 3072 unchanged (PP off here)
    assert not set(P.MT_TILES) & set(P.TILES)
    monkeypatch.setattr(P, "_MT", None)
    monkeypatch.setattr(P, "_PP", None)


def test_dense_gate_and_min_m(monkeypatch):
    monkeypatch.delenv(D.ENV, raising=False)
    assert not D.enabled()
    assert D.enabled({D.ENV: "1"}) and not D.enabled({D.ENV: "0"})
    monkeypatch.setattr(D, "_MIN_M", None)
    monkeypatch.setenv(D.ENV_MIN_M, "2000")
    assert D.min_m() == 2000
    monkeypatch.setattr(D, "_MIN_M", None)
    monkeypatch.delenv(D.ENV_MIN_M)
    assert D.min_m() == D.DEFAULT_MIN_M
    monkeypatch.setattr(D, "_MIN_M", None)


def test_dense_table_and_choose(monkeypatch):
    monkeypatch.delenv(D.ENV_TILE, raising=False)
    monkeypatch.setattr(D, "_MIN_M", None)
    monkeypatch.delenv(D.ENV_MIN_M, raising=False)
    monkeypatch.setattr(D, "_MAX_M", None)
    monkeypatch.delenv(D.ENV_MAX_M, raising=False)
    assert D.max_m() == D.DEFAULT_MAX_M == 3072
    for (n, k), rows in D.TILE_TABLE.items():
        last = 0
        for lo, hi, label in rows:
            assert lo <= hi and lo > last
            last = hi
            assert label is None or (label in D.TILES and D.supported(n, k, label))
            if lo >= D.min_m() and hi <= D.max_m():
                assert D.choose(n, k, lo) == label and D.choose(n, k, hi) == label
            if lo > D.max_m():  # 8K steps stay on cuBLAS by default (D-163)
                assert D.choose(n, k, lo) is None and D.choose(n, k, hi) is None
    # below min M, unknown shapes, unsupported tiles: cuBLAS
    assert D.choose(8192, 3840, 1) is None and D.choose(8192, 3840, D.min_m() - 1) is None
    assert D.choose(1000, 3840, 2048) is None
    monkeypatch.setenv(D.ENV_TILE, "d_t128x256x64_a2x4")
    assert D.choose(3840, 4096, 2048) == "d_t128x256x64_a2x4" and D.choose(1000, 3840, 2048) is None
    assert D.choose(3840, 4096, 4096) is None  # above max M
    monkeypatch.setattr(D, "_MAX_M", None)
    monkeypatch.setenv(D.ENV_MAX_M, "9000")
    assert D.choose(3840, 4096, 4096) == "d_t128x256x64_a2x4"
    monkeypatch.setattr(D, "_MAX_M", None)
    monkeypatch.delenv(D.ENV_MAX_M)
    assert D.choose(3840, 4096, D.min_m() - 1) is None
    monkeypatch.setenv(D.ENV_TILE, "bogus")
    with pytest.raises(ValueError):
        D.choose(3840, 4096, 2048)


def test_target_prefix():
    assert D.target_prefix("language_model.model.layers.3.self_attn.qkv_proj")
    assert D.target_prefix("model.layers.47.mlp.down_proj")
    assert not D.target_prefix("draft_model.model.layers.0.self_attn.qkv_proj")
    assert not D.target_prefix("vision_tower.encoder.layers.0.mlp.fc1")
    assert not D.target_prefix("embedding_projection") and not D.target_prefix("model.embed_vision.embedding_projection")
    assert not D.target_prefix("")


def test_install_wraps_once_and_attach_filters(monkeypatch):
    torch = pytest.importorskip("torch")
    if D.torch is None:
        pytest.skip("runtime imports skipped")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    calls = []

    class Method:
        def process_weights_after_loading(self, layer):
            calls.append(("orig", layer))

    seen = []
    monkeypatch.setattr(D, "maybe_attach", lambda m, l: seen.append(l) or False)
    monkeypatch.setattr(D, "_INSTALLED", set())
    assert D.install(Method) and not D.install(Method)
    Method().process_weights_after_loading("L")
    assert calls == [("orig", "L")] and seen == ["L"]

    # maybe_attach's filters run before anything touches CUDA
    monkeypatch.undo()
    lay = type("L", (), {})()
    lay.prefix, lay.bias = "draft_model.layers.0.self_attn.o_proj", None
    lay.weight = torch.zeros(128, 128, dtype=torch.bfloat16)
    meth = type("M", (), {"_gemm_impl": staticmethod(lambda *a: None)})()
    assert not D.maybe_attach(meth, lay)
    lay.prefix = "model.layers.0.self_attn.o_proj"
    lay._g4_fmlp_target = True
    assert not D.maybe_attach(meth, lay)
    del lay._g4_fmlp_target
    assert not D.maybe_attach(meth, lay)   # CPU weight
