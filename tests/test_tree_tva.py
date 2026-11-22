"""tva attention routing in the tree_spec runtime (G4_TREE_TVA / G4_TVA_CHAIN): the verbatim Gluon kernel copy,
variant tables and launch signature vs kernels/tree_ctx_attn.py, config parsing, the shape rule, workspace views,
chain-plan routing and the -tvc / -tva engine configs. CPU only; torch is needed only for the workspace views."""
import ast
import importlib.util
import pathlib
import sys
import types

import pytest

from g4bench.config import EngineConfig
from g4bench.paths import REPO
from g4bench.patches import tree_spec as P

PATCH_DIR = REPO / "src" / "g4bench" / "patches"
KDIR = REPO / "kernels"


def _load_kernel_mod(name, fname):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, KDIR / fname)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _Seq:
    """Stand-in for md.seq_lens (only .shape[0] is read by the routing)."""
    def __init__(self, n):
        self.shape = (n,)


TVA_BEGIN, TVA_END = "# --- tva kernel begin", "# --- tva kernel end ---"


def _tva_block(path):
    text = pathlib.Path(path).read_text(encoding="utf-8")
    assert text.count(TVA_BEGIN) == 1 and text.count(TVA_END) == 1, path
    return text[text.index(TVA_BEGIN):text.index(TVA_END)]


def test_tva_kernel_is_a_verbatim_copy_of_the_lab_kernel():
    assert _tva_block(PATCH_DIR / "tree_spec.py") == _tva_block(KDIR / "tree_ctx_attn.py")


def _lab_tva_variants():
    tree = ast.parse((KDIR / "tree_ctx_attn.py").read_text(encoding="utf-8"))
    return {c.args[0].value: tuple(ast.literal_eval(a) for a in c.args[1:]) for c in ast.walk(tree)
            if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "_v" and c.args
            and isinstance(c.args[0], ast.Constant)}


def test_tva_variants_and_launch_meta_match_the_lab():
    lab = _lab_tva_variants()
    assert lab and lab == P.TVA_VARIANTS
    TA = _load_kernel_mod("tree_ctx_attn_lab", "tree_ctx_attn.py")
    for name, var in P.TVA_VARIANTS.items():
        v = {**TA.GLOBAL_VARIANTS, **TA.SLIDING_VARIANTS}[name]
        for d in (256, 512):
            assert P.tva_launch_meta(var, d) == TA.launch_meta(v, d), (name, d)
    for table, hd, grp in ((TA.GLOBAL_VARIANTS, 512, 16), (TA.SLIDING_VARIANTS, 256, 2)):
        for name, v in table.items():
            assert TA.fit_error(v, hd, grp) is None, name


def test_tva_launch_passes_exactly_the_kernel_parameters():
    tree = ast.parse((PATCH_DIR / "tree_spec.py").read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_g4_tva_fwd")
    params = [a.arg for a in fn.args.args]
    meta = set(P.tva_launch_meta(P.TVA_VARIANTS["t_m64_n64_c64_w4x2_s3"], 512)) - {"num_warps"}
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Subscript)
             and getattr(n.func.value, "id", "") == "_g4_tva_fwd"]
    assert len(calls) == 1
    c = calls[0]
    kw = [k.arg for k in c.keywords if k.arg is not None]
    assert len(c.args) + len(kw) + len(meta) == len(params)
    assert set(params[len(c.args):]) == set(kw) | meta


def test_tva_config_parsing():
    c = P.TreeConfig({P.ENV: "25,45,64", "G4_TREE_DYN": "1"})
    assert not c.tva and not c.tva_chain
    c = P.TreeConfig({P.ENV: "25,45,64", "G4_TREE_DYN": "1", "G4_TREE_TVA": "1", "G4_TVA_CHAIN": "global",
                      "G4_TVA_CHAIN_MIN_REQS": "2", "G4_TVA_SPLITS_SLIDING": "3",
                      "G4_TVA_VARIANT_GLOBAL": "t_m32_n64_c64_w2x2_s4"})
    assert c.tva == {"global", "sliding"} and c.tva_chain == {"global"} and c.tva_chain_min_reqs == 2
    assert c.tva_splits == {"global": 0, "sliding": 3} and c.tva_variant["global"] == "t_m32_n64_c64_w2x2_s4"
    for bad in ({"G4_TREE_TVA": "local"}, {"G4_TVA_VARIANT_SLIDING": "nope"}, {"G4_TVA_CHAIN_MAX_Q": "1"},
                {"G4_TVA_CHAIN_MIN_REQS": "0"}):
        with pytest.raises(ValueError):
            P.TreeConfig({P.ENV: "25", "G4_TREE_DYN": "1", **bad})


def test_tva_shapes_overrides_and_workspace_views():
    rt = P.TreeRuntime(P.TreeConfig({P.ENV: "64", "G4_TREE_DYN": "1", "G4_TREE_TVA": "1"}))
    rt.sms = 188
    assert rt._tva_shape("global", "tree", 1, 65, 16, 1) == (P.TVA_VARIANTS["t_m32_n64_c64_w2x2_s4"], 5)
    assert rt._tva_shape("global", "chain", 16, 11, 16, 1) == (P.TVA_VARIANTS["t_m64_n64_c64_w4x2_s3"], 3)
    assert rt._tva_shape("sliding", "tree", 1, 26, 2, 8) == (P.TVA_VARIANTS["t_m16_n64_c64_w1x4_s8"], 4)
    var, sp = rt._tva_shape("sliding", "chain", 16, 11, 2, 8)
    assert var in P.TVA_VARIANTS.values() and 1 <= sp <= P.TVA_MAX_SPLITS
    for kind, grp, kvh in (("global", 16, 1), ("sliding", 2, 8)):
        for mode in ("tree", "chain"):
            for r in (1, 2, 4, 16, 64):
                for n in (2, 11, 65):
                    name, s_ = P.tva_default(kind, mode, r, n, grp, kvh, 188)
                    assert name in P.TVA_VARIANTS and 1 <= s_ <= P.TVA_MAX_SPLITS
    rt2 = P.TreeRuntime(P.TreeConfig({P.ENV: "64", "G4_TREE_DYN": "1", "G4_TREE_TVA": "global",
                                      "G4_TVA_SPLITS_GLOBAL": "5", "G4_TVA_VARIANT_GLOBAL": "t_m32_n64_c64_w2x2_s4"}))
    rt2.sms = 188
    assert rt2._tva_shape("global", "tree", 1, 65, 16, 1) == (P.TVA_VARIANTS["t_m32_n64_c64_w2x2_s4"], 5)
    torch = pytest.importorskip("torch")
    g = P.TVA_VARIANTS["t_m64_n64_c64_w4x2_s3"]
    rt.tva_ws = {"global": (torch.empty(11 * 1088 * 512), torch.empty(11 * 1088), torch.empty(11 * 1088),
                            torch.zeros(17, dtype=torch.int32))}
    w = rt._tva_workspace("global", 1, 65, 16, 1, 512, g, 11)
    assert w[0].shape == (1, 11, 1088, 512) and w[1].shape == (1, 11, 1088) and w[3].numel() == 17
    assert rt._tva_workspace("global", 2, 65, 16, 1, 512, g, 11) is None
    assert rt._tva_workspace("sliding", 1, 65, 2, 8, 256, g, 2) is None


def test_tva_chain_plan_routing():
    rt = P.TreeRuntime(P.TreeConfig({P.ENV: "25,45,64", "G4_TREE_DYN": "1", "G4_TVA_CHAIN": "global"}))
    glob = types.SimpleNamespace(sliding_window=None)
    slid = types.SimpleNamespace(sliding_window=(1023, 0))
    target = types.SimpleNamespace()
    md = lambda mq, r: types.SimpleNamespace(max_query_len=mq, seq_lens=_Seq(r))  # noqa: E731
    rt.step = P.NOT_TREE
    p = rt.attn_plan(glob, target, md(11, 16))
    assert isinstance(p, P.ChainPlan) and p.pure and p.max_q == 11
    assert rt.attn_plan(slid, target, md(11, 16)) is None            # kind not listed
    assert rt.attn_plan(glob, target, md(13, 3)) is None             # below min requests (default 4)
    assert isinstance(rt.attn_plan(glob, target, md(13, 4)), P.ChainPlan)
    assert rt.attn_plan(glob, target, md(17, 16)) is None            # q_len above the cap (prefill chunk)
    assert rt.attn_plan(glob, target, md(1, 16)) is None             # plain decode
    rt.step = None                                                   # capture: tree budgets win, else chain
    assert isinstance(rt.attn_plan(glob, target, md(26, 4)), P.TreeStep)
    assert isinstance(rt.attn_plan(glob, target, md(11, 16)), P.ChainPlan)
    assert rt.attn_plan(glob, types.SimpleNamespace(kv_sharing_target_layer_name="x"), md(11, 16)) is None


@pytest.mark.parametrize("suffix,extra", [
    ("tvc", {"G4_TVA_CHAIN": "global,sliding"}),
    ("tva", {"G4_TVA_CHAIN": "global,sliding", "G4_TREE_TVA": "1", "G4_TREE_MAX_CTX": "1048576"})])
def test_tva_configs_change_only_the_tva_switches(suffix, extra):
    lead = "vllm-0.33.0-v2-lead-tree5-c4n25-aw30s-b8704-pc2l16-rk4k"
    e, base = EngineConfig.load(f"{lead}-{suffix}"), EngineConfig.load(lead)
    assert dict(e.env) == {**dict(base.env), **extra}
    assert e.args == base.args and e.raw["image_patches"] == base.raw["image_patches"]
    cfg = P.TreeConfig(e.env)
    assert cfg.tva_chain == {"global", "sliding"} and cfg.tva_chain_min_reqs == 4
    assert cfg.tva == (frozenset(("global", "sliding")) if suffix == "tva" else frozenset())
