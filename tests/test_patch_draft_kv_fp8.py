"""Image patch draft_kv_fp8: anchors, idempotency, registration, env parsing, runtime wiring (CPU only)."""

import types

import pytest

from g4bench.images import VLLM_PATCHES_EXP
from g4bench.metadata import ENV_ALLOWLIST
from g4bench.patches import apply as A
from g4bench.patches import draft_kv_fp8 as P

# Stand-in for the anchored regions of vLLM v0.33.0 worker/gpu/model_runner.py (verbatim anchor lines).
UPSTREAM = '''\
class LoRAModelRunnerMixin:
    pass


class GPUModelRunner(LoRAModelRunnerMixin):
    def initialize_kv_cache(self):
        self.kv_caches = []
        self.model_state.initialize_kv_cache(self.kv_cache_config, self.block_tables)
        return None
'''


def test_patch_applies_once_and_is_idempotent():
    out, changed = P.patch_text(UPSTREAM, runtime_path="/opt/g4patches/draft_kv_fp8.py")
    assert changed and out.count(P.MARKER) == 2
    assert P.patch_text(out, runtime_path="/opt/g4patches/draft_kv_fp8.py") == (out, False)
    compile(out, "model_runner.py", "exec")
    assert out.index("_g4_dkv_setup(self)") > out.index("self.model_state.initialize_kv_cache(")


def test_missing_anchor_raises():
    with pytest.raises(P.PatchError):
        P.patch_text(UPSTREAM.replace("self.model_state.initialize_kv_cache", "self.model_state.init_kv"))


def test_registered_and_gated():
    assert "draft_kv_fp8" in A.KNOWN and "draft_kv_fp8" in VLLM_PATCHES_EXP
    assert VLLM_PATCHES_EXP.index("draft_kv_fp8") > VLLM_PATCHES_EXP.index("tree_spec")
    assert {"G4_DRAFT_KV_FP8", "G4_DRAFT_KV_FP8_MIN_REQS"} <= set(ENV_ALLOWLIST)


def test_unset_env_is_inert(monkeypatch):
    monkeypatch.delenv("G4_DRAFT_KV_FP8", raising=False)
    out, _ = P.patch_text(UPSTREAM, runtime_path="/nonexistent/draft_kv_fp8.py")
    ns: dict = {}
    exec(out, ns)
    calls = []

    class MS:
        def initialize_kv_cache(self, *a):
            calls.append(a)

    r = ns["GPUModelRunner"]()
    r.model_state, r.kv_cache_config, r.block_tables = MS(), "cfg", "bt"
    r.initialize_kv_cache()  # would fail loading the nonexistent runtime if the gate were open
    assert calls == [("cfg", "bt")]
    monkeypatch.setenv("G4_DRAFT_KV_FP8", "0")
    r.initialize_kv_cache()


def test_parse_kinds():
    assert P.parse_kinds("") == () and P.parse_kinds("0") == ()
    assert P.parse_kinds("1") == ("sliding",) == P.parse_kinds("sliding")
    assert P.parse_kinds("all") == ("sliding", "full") and P.parse_kinds(" Full ") == ("full",)
    with pytest.raises(ValueError):
        P.parse_kinds("fp8")


def test_is_sliding():
    assert P._is_sliding(types.SimpleNamespace(sliding_window=(1023, 0)))
    assert not P._is_sliding(types.SimpleNamespace(sliding_window=(-1, -1)))
    assert not P._is_sliding(types.SimpleNamespace())


def test_dense_like_keeps_dimension_order():
    torch = pytest.importorskip("torch")
    raw = torch.zeros(3, 16, 8, 64, dtype=torch.bfloat16)  # (blocks, block_size, heads, 2*hd) physical
    kv = raw.permute(0, 2, 1, 3)  # logical (blocks, heads, block_size, 2*hd), as vLLM's LBNHC views
    sh = P.dense_like(kv, torch.uint8)
    assert sh.shape == kv.shape and sh.stride() == kv.stride() and int(sh.sum()) == 0
    sh2 = P.dense_like(torch.zeros(2, 4, 8, 16), torch.float32)
    assert sh2.is_contiguous()


def test_setup_wires_mirror_and_draft_read(monkeypatch):
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("no float8 dtype")
    rc_calls, fwd_calls, upd_calls = [], [], []
    fake_rc = types.ModuleType("vllm.v1.attention.ops.triton_reshape_and_cache_flash")
    fake_rc.triton_reshape_and_cache_flash = lambda *a: rc_calls.append(a)
    fake_ua = types.ModuleType("vllm.v1.attention.ops.triton_unified_attention")

    class KVQuantMode:
        NONE = 0
        FP8_PER_TENSOR = 1

    fake_ua.KVQuantMode = KVQuantMode
    import sys
    for n in ("vllm", "vllm.v1", "vllm.v1.attention", "vllm.v1.attention.ops"):
        monkeypatch.setitem(sys.modules, n, sys.modules.get(n) or types.ModuleType(n))
    monkeypatch.setitem(sys.modules, fake_rc.__name__, fake_rc)
    monkeypatch.setitem(sys.modules, fake_ua.__name__, fake_ua)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (64 * 2**30, 96 * 2**30))

    class TritonAttentionImpl:
        def __init__(self, sw):
            self.sliding_window, self.kv_cache_dtype, self.head_size = sw, "auto", 4
            self._kv_quant_mode = KVQuantMode.NONE

        def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
            upd_calls.append(kv_cache)

        def forward(self, layer, query, key, value, kv_cache, attn_metadata, output=None):
            fwd_calls.append((kv_cache, self._kv_quant_mode))
            return output

    def layer(sw, tgt=None):
        lay = types.SimpleNamespace(impl=TritonAttentionImpl(sw), _k_scale=1.0, _v_scale=1.0)
        if tgt:
            lay.kv_sharing_target_layer_name = tgt
        else:
            lay.kv_cache = torch.zeros(2, 2, 4, 8, dtype=torch.bfloat16)
        return lay

    ctx = {"t.46": layer((1023, 0)), "t.47": layer((-1, -1)), "d.0": layer((1023, 0), "t.46"),
           "d.1": layer((1023, 0), "t.46"), "d.3": layer((-1, -1), "t.47")}
    runner = types.SimpleNamespace(compilation_config=types.SimpleNamespace(static_forward_context=ctx))
    monkeypatch.setenv("G4_DRAFT_KV_FP8", "sliding")
    P.setup(runner)
    assert hasattr(ctx["t.46"], "_g4_dkv_shadow") and not hasattr(ctx["t.47"], "_g4_dkv_shadow")
    sh = ctx["t.46"]._g4_dkv_shadow
    assert sh.dtype == torch.float8_e4m3fn and sh.shape == ctx["t.46"].kv_cache.shape
    t46 = ctx["t.46"]
    t46.impl.do_kv_cache_update(t46, "k", "v", t46.kv_cache, "slots")
    assert upd_calls == [t46.kv_cache] and len(rc_calls) == 1 and rc_calls[0][5] == "fp8_e4m3"
    d0 = ctx["d.0"]
    big = types.SimpleNamespace(seq_lens=torch.zeros(8), max_query_len=1)
    small = types.SimpleNamespace(seq_lens=torch.zeros(4), max_query_len=1)
    long_q = types.SimpleNamespace(seq_lens=torch.zeros(8), max_query_len=64)
    q8 = torch.zeros(8)
    d0.impl.forward(d0, q8, None, None, t46.kv_cache, big, output="o")
    d0.impl.forward(d0, q8, None, None, t46.kv_cache, small, output="o")
    assert fwd_calls[0][0] is sh and fwd_calls[0][1] == KVQuantMode.FP8_PER_TENSOR
    assert fwd_calls[1][0] is t46.kv_cache and fwd_calls[1][1] == KVQuantMode.NONE
    assert d0.impl._kv_quant_mode == KVQuantMode.NONE
    d0.impl.forward(d0, q8, None, None, t46.kv_cache, long_q, output="o")
    assert fwd_calls.pop()[0] is t46.kv_cache
    ctx["d.3"].impl.forward(ctx["d.3"], torch.zeros(8), None, None, ctx["t.47"].kv_cache, big)
    assert fwd_calls[2][0] is ctx["t.47"].kv_cache
    # a second setup (MRv2 re-initialises the KV cache) wraps the upstream methods again, not the wrappers
    P.setup(runner)
    sh2 = ctx["t.46"]._g4_dkv_shadow
    t46.impl.do_kv_cache_update(t46, "k", "v", t46.kv_cache, "slots")
    assert len(upd_calls) == 2 and len(rc_calls) == 2 and rc_calls[1][2] is not rc_calls[0][2]
    d0.impl.forward(d0, q8, None, None, t46.kv_cache, big, output="o")
    assert fwd_calls[3][0] is sh2 and len(fwd_calls) == 4


def test_full_layer_reads_fp8_only_on_split_k():
    torch = pytest.importorskip("torch")
    md = types.SimpleNamespace(seq_threshold_3D=192, softmax_segm_max=torch.zeros(256, 16, 16),
                               num_par_softmax_segments=16)
    assert P.split_k_3d(md, 64, 1, 64) and P.split_k_3d(md, 16, 8, 128)
    assert not P.split_k_3d(md, 64, 4, 256)  # 256 rows > threshold 192: 2D
    assert not P.split_k_3d(md, 16, 1, 300)  # scratch rows < query tokens: 2D
    assert not P.split_k_3d(types.SimpleNamespace(seq_threshold_3D=None), 8, 1, 8)
