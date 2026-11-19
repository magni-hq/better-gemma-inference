"""Image patch prefill_gemm_tune (D-097): anchors and idempotency on a verbatim excerpt of vLLM v0.33.0
layers/linear.py, env guard and wiring, env parsing, bucket math, TunableOp result/CSV generation, padding/slicing
on CPU tensors (with and without bias), the op's dispatch (pad vs exact M) and its fake impl. No CUDA needed."""
import os
import pathlib
import sys
import types

import pytest

from g4bench.config import EngineConfig
from g4bench.images import VLLM_PATCHES, VLLM_PATCHES_EXP
from g4bench.metadata import ENV_ALLOWLIST
from g4bench.patches import apply as A
from g4bench.patches import prefill_gemm_tune as P

CONFIG, BASE = "vllm-0.33.0-v2-lead-pgt", "vllm-0.33.0-v2-lead-pfa4s"
RUNTIME_MOD = f"g4patch_runtime_{P.NAME}"

# Verbatim from vLLM v0.33.0 vllm/model_executor/layers/linear.py: line 48 and lines 166-242
# (UnquantizedLinearMethod), everything the patch anchors on. Set G4_VLLM_LINEAR=<path to the pinned upstream file>
# to also run the anchor test against the real 1833-line file.
EXCERPT = '''\
logger = init_logger(__name__)


class UnquantizedLinearMethod(LinearMethodBase):
    """Linear method without quantization."""

    supports_pre_processed_weights = True

    def __init__(self) -> None:
        config = get_current_vllm_config_or_none()
        linear_backend = (
            config.kernel_config.linear_backend if config is not None else "auto"
        )
        self._gemm_impl = dispatch_unquantized_gemm(linear_backend)

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        # This method creates unquantized linear weights.
        # The weights are not quantized, and they are not sharded.
        # The amount of memory allocated for the weights is
        # sum(output_partition_sizes) * input_size_per_partition.
        weight_loader = extra_weight_attrs.pop("weight_loader")
        weight = ModelWeightParameter(
            data=torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )

        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if current_platform.is_cpu():
            # MLA's kv_b_proj (see `_cpu_skip_gemm_dispatch`): not
            # perf-critical, so skip packing and use a plain fallback.
            if getattr(layer, "_cpu_skip_gemm_dispatch", False):
                layer.cpu_linear = torch.nn.functional.linear
                return

            from vllm.model_executor.layers.utils import dispatch_cpu_unquantized_gemm

            dispatch_cpu_unquantized_gemm(layer, remove_weight=True)
        elif current_platform.is_xpu():
            # Opt-in: F.linear on XPU is faster with an N-contiguous (N, K) weight
            # when K > N, but oneDNN's ab-weights matmul is not run-to-run bitwise
            # bitwise reproducible. Off by default.
            weight = layer.weight.data
            if (
                envs.VLLM_XPU_FORCE_N_CONTIG_WEIGHT
                and weight.ndim == 2
                and weight.stride(0) != 1
            ):
                layer.weight.data = weight.t().contiguous().t()
        elif current_platform.is_rocm():
            layer.weight.data = maybe_pad_weight_avoid_cache_aliasing(layer.weight.data)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if envs.VLLM_BATCH_INVARIANT and (
            current_platform.is_cuda_alike() or current_platform.is_xpu()
        ):
            return linear_batch_invariant(x, layer.weight, bias)
        return self._gemm_impl(layer, x, layer.weight, bias)
'''


def _stub_ns() -> dict:
    """Namespace that makes EXCERPT executable without vLLM/torch."""
    class _Plat:
        @staticmethod
        def is_cpu():
            return False

        is_xpu = is_rocm = is_cuda_alike = is_cpu

    def default_unquantized_gemm(layer, x, weight, bias=None):
        return ("upstream", x, weight, bias)

    return {
        "init_logger": lambda name: None,
        "LinearMethodBase": object,
        "get_current_vllm_config_or_none": lambda: None,
        "dispatch_unquantized_gemm": lambda backend: default_unquantized_gemm,
        "current_platform": _Plat(),
        "torch": types.SimpleNamespace(nn=types.SimpleNamespace(Module=object), Tensor=object, dtype=object),
        "envs": types.SimpleNamespace(VLLM_BATCH_INVARIANT=False),
    }


def _exec(src: str) -> dict:
    ns = _stub_ns()
    exec(compile(src, "linear_excerpt", "exec"), ns)  # noqa: S102 - test excerpt
    return ns


# ------------------------------------------------------------------------------------------------ text patch
def test_patch_applies_once_and_is_idempotent():
    out, changed = P.patch_text(EXCERPT)
    assert changed and out.count(P.MARKER) == 2
    assert P.patch_text(out) == (out, False)
    compile(out, "patched", "exec")
    assert "_g4_pgt().attach(self, layer)" in out
    # apply() itself is untouched: dynamo traces it
    assert "        return self._gemm_impl(layer, x, layer.weight, bias)\n" in out


def test_real_upstream_file_if_available():
    path = os.environ.get("G4_VLLM_LINEAR")
    if not path:
        pytest.skip("G4_VLLM_LINEAR not set")
    src = pathlib.Path(path).read_text(encoding="utf-8")
    out, changed = P.patch_text(src)
    assert changed and P.patch_text(out) == (out, False)
    compile(out, "linear.py", "exec")


def test_anchor_errors():
    with pytest.raises(P.PatchError):
        P.patch_text(EXCERPT.replace("logger = init_logger(__name__)\n", ""))
    with pytest.raises(P.PatchError):
        P.patch_text(EXCERPT + "\n" + P.PWAL_ANCHOR)
    out, _ = P.patch_text(EXCERPT)
    with pytest.raises(P.PatchError):  # marker present but a block missing
        P.patch_text(out.replace("            _g4_pgt().attach(self, layer)\n", ""))


def test_apply_on_package_dir(tmp_path):
    f = tmp_path / P.RELPATH
    f.parent.mkdir(parents=True)
    f.write_text(EXCERPT, encoding="utf-8")
    assert "patched" in A.apply(P.NAME, package_dir=tmp_path)
    assert "already applied" in A.apply(P.NAME, package_dir=tmp_path)


def test_registered():
    assert P.NAME in A.KNOWN
    assert P.NAME in VLLM_PATCHES_EXP and P.NAME not in VLLM_PATCHES
    assert all(e in ENV_ALLOWLIST for e in P.ENVS)


def test_config_is_lead_plus_patch():
    e, base = EngineConfig.load(CONFIG), EngineConfig.load(BASE)
    assert e.raw["image_patches"] == base.raw["image_patches"] + [P.NAME]
    assert e.args == base.args
    assert {k: v for k, v in e.env.items() if not k.startswith("G4_PREFILL_GEMM_")} == base.env
    assert e.env[P.ENV] == "1" and e.env["VLLM_DISABLE_COMPILE_CACHE"] == "1"


# ------------------------------------------------------------------------------------------- guard and wiring
@pytest.mark.parametrize("value", [None, "", "0", "true"])
def test_inactive_without_env_is_upstream(monkeypatch, value):
    monkeypatch.delenv(P.ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(P.ENV, value)
    sys.modules.pop(RUNTIME_MOD, None)
    ns = _exec(P.patch_text(EXCERPT, runtime_path="/nonexistent/never_imported.py")[0])
    m = ns["UnquantizedLinearMethod"]()
    impl = m._gemm_impl
    m.process_weights_after_loading(types.SimpleNamespace(weight=None, prefix="model.layers.0.mlp.down_proj"))
    assert m._gemm_impl is impl and RUNTIME_MOD not in sys.modules
    assert m.apply(types.SimpleNamespace(weight="W"), "x")[0] == "upstream"


def test_enabled_loads_runtime_and_calls_attach(monkeypatch):
    monkeypatch.setenv(P.ENV, "1")
    calls = []
    fake = types.ModuleType(RUNTIME_MOD)
    fake.attach = lambda method, layer: calls.append((method, layer))
    monkeypatch.setitem(sys.modules, RUNTIME_MOD, fake)
    ns = _exec(P.patch_text(EXCERPT)[0])
    m = ns["UnquantizedLinearMethod"]()
    layer = types.SimpleNamespace(weight=None, prefix="model.layers.0.mlp.down_proj")
    m.process_weights_after_loading(layer)
    assert calls == [(m, layer)]


# ------------------------------------------------------------------------------------------------ pure helpers
def test_env_defaults_and_overrides():
    c = P.config_from_env({})
    assert (c.mode, c.min_m, c.bucket, c.max_m, c.tune_ms, c.tune_iters, c.tune_file) == \
        ("share", 512, 128, None, 30, 100, None)
    c = P.config_from_env({P.ENV_MODE: " PAD ", P.ENV_MIN_M: "256", P.ENV_BUCKET: "64", P.ENV_MAX_M: "4096",
                           P.ENV_TUNE_MS: "60", P.ENV_TUNE_ITERS: "20", P.ENV_TUNE_FILE: "/v/t.csv"})
    assert c == P.Config("pad", 256, 64, 4096, 60, 20, "/v/t.csv")
    for bad in ({P.ENV_MODE: "fast"}, {P.ENV_BUCKET: "0"}, {P.ENV_MIN_M: "x"}, {P.ENV_TUNE_MS: "-1"}):
        with pytest.raises(ValueError):
            P.config_from_env(bad)


def test_bucket_math():
    b = P.bucket_list(512, 128, 8192)
    assert b[0] == 640 and b[-1] == 8192 and len(b) == 60 and all(x % 128 == 0 for x in b)
    assert P.bucket_list(512, 128, 8000)[-1] == 8064
    assert P.bucket_list(500, 128, 1000) == [512, 640, 768, 896, 1024]
    assert P.bucket_list(512, 128, 512) == []
    assert [P.bucket_of(m, 128) for m in (513, 640, 641, 8192)] == [640, 640, 768, 8192]
    assert list(P.bucket_rows(640, 128, 512)) == list(range(513, 641))
    assert list(P.bucket_rows(768, 128, 512)) == list(range(641, 769))
    # every M in (min_m, max] lands in exactly one bucket's rows
    seen = [m for mb in b for m in P.bucket_rows(mb, 128, 512)]
    assert seen == list(range(513, 8193))


RESULTS = (  # torch.cuda.tunable.get_results() rows (format of results/kernels/*gemm_bench-2e8693*)
    ("GemmTunableOp_BFloat16_TN", "tn_8192_640_3840_ld_3840_3840_8192",
     "Gemm_Cublaslt_id_21_tile_24_stages_9_splitk_5_red_1_swizzle_0_custom_0_inner_0_cluster_0", 0.15),
    ("GemmTunableOp_BFloat16_TN", "tn_8192_768_3840_ld_3840_3840_8192", "Default", 0.16),
    ("GemmTunableOp_BFloat16_TN", "tn_3840_640_4096_ld_4096_4096_3840", "Gemm_Cublaslt_id_21_x", 0.09),
    ("GemmTunableOp_BFloat16_NN", "nn_8192_640_3840_ld_8192_3840_8192", "Gemm_Cublaslt_id_1", 0.1),
    ("GemmAndBiasTunableOp_BFloat16_TN", "tn_8192_640_3840_ld_3840_3840_8192", "Gemm_Cublaslt_id_2", 0.1),
    ("GemmTunableOp_BFloat16_TN", "tn_8192_900_3840_ld_3840_3840_8192", "Gemm_Cublaslt_id_3", 0.2),  # not a bucket
)


def test_bucket_results_filters_shape_op_and_buckets():
    e = P.bucket_results(RESULTS, 8192, 3840, [640, 768, 896])
    assert sorted(e) == [640, 768]
    assert e[640] == ("GemmTunableOp_BFloat16_TN", "ld_3840_3840_8192", RESULTS[0][2], 0.15)
    assert e[768][2] == "Default"


def test_share_lines():
    e = P.bucket_results(RESULTS, 8192, 3840, [640, 768])
    lines = P.share_lines(8192, 3840, e, 128, 512)
    assert len(lines) == 127  # 513..639 for bucket 640; bucket 768 is Default -> nothing
    assert lines[0] == f"GemmTunableOp_BFloat16_TN,tn_8192_513_3840_ld_3840_3840_8192,{RESULTS[0][2]},0.15"
    assert all(len(line.split(",")) == 4 for line in lines)
    assert P.share_lines(8192, 3840, e, 128, 512, only_rows={640: (513,)}) == [lines[0]]
    assert P.share_lines(8192, 3840, e, 128, 512, only_rows={640: (640,)}) == []  # Mb itself is never re-added
    assert P.validator_lines([("PT_VERSION", "2.14.0")]) == ["Validator,PT_VERSION,2.14.0"]
    assert P.validator_lines({"A": "1"}) == ["Validator,A,1"]


# ---------------------------------------------------------------------------------------------- torch (CPU)
@pytest.fixture
def torch():
    return pytest.importorskip("torch")


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("m,mb", [(513, 640), (700, 768), (640, 640)])
def test_padded_linear_matches_plain(torch, with_bias, m, mb):
    g = torch.Generator().manual_seed(m)
    x = torch.randn(m, 48, generator=g)
    w = torch.randn(40, 48, generator=g)
    b = torch.randn(40, generator=g) if with_bias else None
    seen = []

    def lin(xx, ww, bb):
        seen.append(tuple(xx.shape))
        return torch.nn.functional.linear(xx, ww, bb)

    y = P.padded_linear(x, w, b, mb, linear=lin)
    assert seen == [(mb, 48)] and tuple(y.shape) == (m, 40) and y.is_contiguous()
    torch.testing.assert_close(y, torch.nn.functional.linear(x, w, b), rtol=1e-5, atol=1e-5)


def test_fake_op_shape(torch):
    op = P.get_op()
    x = torch.empty(3, 5, 48, device="meta", dtype=torch.bfloat16)
    w = torch.empty(40, 48, device="meta", dtype=torch.bfloat16)
    y = op(x, w, None)
    assert tuple(y.shape) == (3, 5, 40) and y.dtype == torch.bfloat16 and y.device.type == "meta"
    assert tuple(P.fake_linear(x, w, torch.empty(40, device="meta")).shape) == (3, 5, 40)


def test_cpu_op_is_plain_linear(torch, monkeypatch):
    monkeypatch.setattr(P, "_CFG", P.config_from_env({}))
    x = torch.randn(2, 600, 16)
    w = torch.randn(8, 16)
    b = torch.randn(8)
    torch.testing.assert_close(P.get_op()(x, w, b), torch.nn.functional.linear(x, w, b))
    torch.testing.assert_close(P.get_op()(x[:, :3], w, None), torch.nn.functional.linear(x[:, :3], w))


@pytest.mark.parametrize("shared,m,expect_rows", [
    (True, 700, 700),    # share: exact M through the tuned call
    (False, 700, 768),   # bucket not shared: padded to the bucket
    (False, 768, 768),   # exact bucket: no padding
    (True, 400, None),   # <= MIN_M: upstream, no tuned call
    (True, 9000, None),  # above the largest bucket: upstream
])
def test_dispatch(torch, monkeypatch, shared, m, expect_rows):
    monkeypatch.setattr(P, "_CFG", P.config_from_env({}))
    monkeypatch.setattr(P, "_on_cuda", lambda x: True)
    st = P._Shape("k", P.bucket_list(512, 128, 8192))
    st.tuned = True
    if shared:
        st.shared = set(st.buckets)
    monkeypatch.setattr(P, "_shape_for", lambda *a: st)
    rows = []

    def tuned(xx, ww, bb):
        rows.append(xx.shape[0])
        return torch.nn.functional.linear(xx, ww, bb)

    monkeypatch.setattr(P, "_tuned_linear", tuned)
    x = torch.randn(m, 16)
    w = torch.randn(8, 16)
    b = torch.randn(8)
    y = P.linear_impl(x, w, b)
    assert rows == ([] if expect_rows is None else [expect_rows])
    torch.testing.assert_close(y, torch.nn.functional.linear(x, w, b), rtol=1e-5, atol=1e-5)


class _W:
    """Weight stand-in that claims to be a CUDA BF16 matrix (attach only inspects metadata)."""

    def __init__(self, torch):
        self.is_cuda, self.dtype, self.shape = True, torch.bfloat16, (8, 16)

    def dim(self):
        return 2


def test_attach_target_only(torch, monkeypatch):
    monkeypatch.setattr(P, "_CFG", P.config_from_env({P.ENV_MAX_M: "4096"}))
    monkeypatch.setattr(P, "_MAX_M", None)

    def default_unquantized_gemm(layer, x, weight, bias=None):
        return "upstream"

    def other_backend(layer, x, weight, bias=None):
        return "flashinfer"

    def method(impl):
        return types.SimpleNamespace(_gemm_impl=impl)

    tgt = types.SimpleNamespace(weight=_W(torch), prefix="language_model.model.layers.3.mlp.gate_up_proj")
    m = method(default_unquantized_gemm)
    assert P.attach(m, tgt) and m._gemm_impl is not default_unquantized_gemm and P._MAX_M == 4096
    assert not P.attach(m, tgt)  # idempotent
    x, w = torch.randn(4, 16), torch.randn(8, 16)
    torch.testing.assert_close(m._gemm_impl(tgt, x, w, None), torch.nn.functional.linear(x, w))
    for layer, impl in [
        (types.SimpleNamespace(weight=_W(torch), prefix="draft_model.layers.0.mlp.down_proj"), default_unquantized_gemm),
        (types.SimpleNamespace(weight=_W(torch), prefix="vision_tower.encoder.layers.0.fc1"), default_unquantized_gemm),
        (types.SimpleNamespace(weight=torch.randn(8, 16), prefix="model.layers.0.o_proj"), default_unquantized_gemm),
        (tgt, other_backend),
    ]:
        mm = method(impl)
        assert not P.attach(mm, layer) and mm._gemm_impl is impl
