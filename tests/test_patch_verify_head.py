"""Image patch verify_head: text patch (CPU), gating, and on a GPU the softcap table, certificate and forced fallback.

The GPU tests run in the vLLM image: g4bench modal script --path kernels/engine_tests.py --execute -- tests/test_patch_verify_head.py
"""

import types

import pytest

from g4bench.images import VLLM_PATCHES_EXP
from g4bench.metadata import ENV_ALLOWLIST
from g4bench.patches import apply as A
from g4bench.patches import tree_spec as TS
from g4bench.patches import verify_head as P

# Stand-in for the anchored regions of vLLM v0.33.0 worker/gpu/model_runner.py (verbatim anchor lines).
UPSTREAM = '''\
class LoRAModelRunnerMixin:
    pass


class GPUModelRunner(LoRAModelRunnerMixin):
    def load_model(self):
        if True:
            if True:
                if True:
                    self.speculator.load_model(self.model)

    def _dummy_sampler_run(self, hidden_states):
        logits = self.model.compute_logits(hidden_states)
        return logits

    def sample(self, hidden_states, input_batch, grammar_output):
        if True:
            sample_hidden_states = hidden_states[input_batch.logits_indices]
            logits = self.model.compute_logits(sample_hidden_states)
        return logits
'''


def test_patch_applies_once_and_is_idempotent():
    out, changed = P.patch_text(UPSTREAM, runtime_path="/opt/g4patches/verify_head.py")
    assert changed and P.patch_text(out, runtime_path="/opt/g4patches/verify_head.py") == (out, False)
    compile(out, "model_runner.py", "exec")
    assert out.index('_g4_vh("arm"') < out.index("compute_logits(sample_hidden_states)")
    with pytest.raises(P.PatchError):
        P.patch_text(UPSTREAM.replace("sample_hidden_states)", "hs)"))


def test_shares_the_load_anchor_with_tree_spec_in_either_order():
    ts = TS.BIND_ANCHOR + TS.BIND_ADD
    first = UPSTREAM.replace(TS.BIND_ANCHOR, ts)
    out, _ = P.patch_text(first)
    assert out.count(ts) == 1 and out.count(P.LOAD_ADD) == 1
    out, _ = P.patch_text(UPSTREAM)
    assert out.count(TS.BIND_ANCHOR) == 1


def test_registered():
    assert "verify_head" in A.KNOWN and VLLM_PATCHES_EXP.index("verify_head") > VLLM_PATCHES_EXP.index("tree_spec")
    assert set(P.ENVS) <= set(ENV_ALLOWLIST)


def test_unset_env_is_inert(monkeypatch):
    for e in P.ENVS:
        monkeypatch.delenv(e, raising=False)
    out, _ = P.patch_text(UPSTREAM, runtime_path="/nonexistent/verify_head.py")
    ns: dict = {}
    exec(out, ns)
    r = ns["GPUModelRunner"]()
    r.model = types.SimpleNamespace(compute_logits=lambda h: ("upstream", h))
    r.speculator = types.SimpleNamespace(load_model=lambda m: None)
    r.load_model()  # would fail loading the nonexistent runtime if the gate were open
    assert r.sample({0: "h"}, types.SimpleNamespace(logits_indices=0), None) == ("upstream", "h")


def _runner(np, **over):
    kw = dict(temp=0.0, needs=False, dims=None, nans=False, mask=False, fly=None, sharder=None)
    kw.update(over)
    sampler = types.SimpleNamespace(
        compute_nans=kw["nans"], return_sampling_mask=kw["mask"],
        sampling_states=types.SimpleNamespace(temperature=types.SimpleNamespace(np=np.array([0.0, kw["temp"]]))),
        needs_logits_processing=np.array([False, kw["needs"]]), get_logprobs_dims=lambda idx: kw["dims"])
    return types.SimpleNamespace(sampler=sampler, batch_sharder=kw["sharder"],
                                 rejection_sampler=types.SimpleNamespace(fly_window_size=kw["fly"]))


def test_argmax_only_gate():
    np = pytest.importorskip("numpy")
    ib = types.SimpleNamespace(num_reqs=2, idx_mapping_np=np.array([0, 1]))
    assert P.argmax_only(_runner(np), ib, None)
    assert not P.argmax_only(_runner(np), ib, object())                     # grammar
    for over in (dict(temp=1.0), dict(needs=True), dict(dims=(0, 0)), dict(dims=(2, 0)), dict(nans=True),
                 dict(mask=True), dict(fly=4), dict(sharder=object())):
        assert not P.argmax_only(_runner(np, **over), ib, None), over
    assert not P.argmax_only(_runner(np), types.SimpleNamespace(num_reqs=0, idx_mapping_np=np.array([])), None)


# ------------------------------------------------------------------------------------------------- GPU (vLLM image)
CAP = 30.0


def _gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or P.triton is None:
        pytest.skip("needs a GPU and triton")
    return torch


def _head(torch, V=4096, D=512, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    W = (torch.randn(V, D, device="cuda", generator=g) / D**0.5).to(torch.bfloat16)
    return W, g


def _reference(torch, x, W):
    return P.cap_chain(torch.nn.functional.linear(x, W), CAP)


def test_lut_is_bit_identical_on_every_bf16_value():
    torch = _gpu()
    v = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    got = P.lut_inplace(v.clone(), P.build_lut(CAP, "cuda"))
    assert torch.equal(got.view(torch.int16), P.cap_chain(v, CAP).view(torch.int16))


@pytest.mark.parametrize("m", [1, 7, 16, 17, 65, 80, 81, 104])
def test_confident_rows_certify_and_match(m):
    torch = _gpu()
    W, g = _head(torch)
    x = (W[torch.randint(0, W.shape[0], (m,), device="cuda", generator=g)].float() * 25).to(torch.bfloat16)
    q = P.QHead(W, CAP)
    _, _, ok = q.scan(x)
    assert bool(ok.all())
    assert torch.equal(q(x).argmax(-1), _reference(torch, x, W).argmax(-1))


def test_certificate_fails_on_crowded_rows_and_the_fallback_restores_the_exact_head():
    torch = _gpu()
    W, g = _head(torch)
    # 300 tokens closer to each other than the quantization error: the top-32 by upper bound cannot be proven complete.
    W[100:400] = (W[100:101].float() + torch.randn(300, W.shape[1], device="cuda", generator=g) * 2e-5).to(
        torch.bfloat16)
    x = (W[[100, 2000, 150, 3000]].float() * 25).to(torch.bfloat16)   # rows 0, 2 crowded; 1, 3 confident
    q = P.QHead(W, CAP)
    _, _, ok = q.scan(x)
    assert ok.tolist() == [False, True, False, True]
    out, ref = q(x), _reference(torch, x, W)
    # failed rows carry the complete head (no -inf left), certified rows only the shortlist
    assert bool(torch.isfinite(out[[0, 2]]).all()) and int(torch.isfinite(out[1]).sum()) == 32
    assert (out[[0, 2]].float() - ref[[0, 2]].float()).abs().max() <= 0.25   # one BF16 ulp at these magnitudes
    best = ref.float().gather(1, out.argmax(-1, keepdim=True))[:, 0]
    assert bool((best >= ref.float().amax(1) - 0.25).all())


def test_every_row_can_be_forced_through_the_fallback(monkeypatch):
    torch = _gpu()
    W, g = _head(torch)
    x = (W[torch.randint(0, W.shape[0], (70,), device="cuda", generator=g)].float() * 25).to(torch.bfloat16)
    q = P.QHead(W, CAP)
    real = q.scan

    def none_certified(h):     # wrong shortlist AND no certificate: only the fallback can produce the answer
        ids, ex, ok = real(h)
        return torch.zeros_like(ids), torch.full_like(ex, -5.0), torch.zeros_like(ok)

    monkeypatch.setattr(q, "scan", none_certified)
    q.fails = torch.zeros(2, dtype=torch.int64, device="cuda")
    assert torch.equal(q(x).argmax(-1), _reference(torch, x, W).argmax(-1))
    assert q.fails.tolist() == [70, 70]


def test_nan_rows_fall_back_and_suppressed_tokens_never_win():
    torch = _gpu()
    W, _ = _head(torch)
    x = (W[[5, 6, 7]].float() * 25).to(torch.bfloat16)
    x[1] = float("nan")
    q = P.QHead(W, CAP, suppress=(5,))
    out = q(x)
    assert bool(torch.isnan(out[1]).all()) and int(out[2].argmax()) == 7
    ref = _reference(torch, x, W)
    ref[:, 5] = float("-inf")
    out[:, 5] = float("-inf")              # what gemma4_mm.compute_logits does after the head
    assert int(out[0].argmax()) == int(ref[0].argmax()) != 5


def test_forward_matches_the_installed_logits_processor():
    """The real vLLM class (its own signatures and softcap ops), bitwise, not a stand-in."""
    torch = _gpu()
    LP = pytest.importorskip("vllm.model_executor.layers.logits_processor").LogitsProcessor
    W, _ = _head(torch)
    lm_head = types.SimpleNamespace(weight=W, tp_size=1, quant_method=types.SimpleNamespace(
        apply=lambda layer, x, bias=None: torch.nn.functional.linear(x, layer.weight, bias)))
    from vllm.config import VllmConfig, set_current_vllm_config
    with set_current_vllm_config(VllmConfig()):
        lp = LP(W.shape[0], soft_cap=CAP)
    lp.head_dtype = None
    x = (W[:40].float() * 25).to(torch.bfloat16)
    ref = lp(lm_head, x)
    st = P.State()
    st.qhead, st.max_m = P.QHead(W, CAP), 104
    lp.forward = P.make_forward(lp, lm_head, P.build_lut(CAP, "cuda"), st)
    assert torch.equal(lp(lm_head, x).view(torch.int16), ref.view(torch.int16))
    st.armed = True
    assert torch.equal(lp(lm_head, x).argmax(-1), ref.argmax(-1)) and st.calls["q"] == 1


def test_forward_routes_by_armed_and_rows():
    torch = _gpu()
    W, _ = _head(torch)
    head = types.SimpleNamespace(weight=W)

    def get_logits(hidden_states, lm_head, embedding_bias, skip_gather=False):  # upstream's parameter order
        assert lm_head is head and torch.is_tensor(hidden_states)
        return torch.nn.functional.linear(hidden_states, W)

    lp = types.SimpleNamespace(soft_cap=CAP, forward=lambda *a: "upstream", _get_logits=get_logits)
    st = P.State()
    st.qhead, st.max_m = P.QHead(W, CAP), 8
    fwd = P.make_forward(lp, head, P.build_lut(CAP, "cuda"), st)
    x = (W[:4].float() * 25).to(torch.bfloat16)
    exact = fwd(head, x)
    assert torch.equal(exact.view(torch.int16), _reference(torch, x, W).view(torch.int16))
    st.armed = True
    assert torch.equal(fwd(head, x).argmax(-1), exact.argmax(-1)) and st.calls["q"] == 1 and not st.armed
    st.armed = True
    fwd(head, (W[:9].float() * 25).to(torch.bfloat16))          # more rows than max_m: the table path
    assert st.calls == {"q": 1, "lut": 2, "upstream": 0}
    assert fwd(object(), x) == "upstream"
