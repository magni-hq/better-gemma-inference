"""Image patch last_layer_tail (D-159): anchors, idempotency, registration, arming rules, row selection, work table."""

import types

import pytest

from g4bench.images import VLLM_PATCHES_EXP
from g4bench.metadata import ENV_ALLOWLIST
from g4bench.patches import apply as A
from g4bench.patches import last_layer_tail as P
from g4bench.patches import last_layer_tail_arm as R

GEMMA = '''\
class Gemma4Attention(nn.Module):
    def forward(self, attn_output):
        output, _ = self.o_proj(attn_output)

        return output


class Gemma4DecoderLayer(nn.Module):
    def __init__(self, config, prefix, layer_idx):
        self.register_buffer("layer_scalar", torch.ones(1))

    def forward(self, hidden_states):
        hidden_states = self.mlp(hidden_states)
        return hidden_states
'''
RUNNER = '''\
def execute_model(self, batch_desc, input_batch, dummy_run):
    if True:
        # Run model.
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            pass
'''


@pytest.mark.parametrize("mod,src", [(P, GEMMA), (R, RUNNER)])
def test_registered_once_and_idempotent(mod, src):
    assert mod.NAME in A.KNOWN and mod.NAME in VLLM_PATCHES_EXP and P.ENV in ENV_ALLOWLIST
    assert VLLM_PATCHES_EXP.index(P.NAME) > VLLM_PATCHES_EXP.index("fused_mlp")
    out, changed = mod.patch_text(src)
    assert changed and mod.patch_text(out) == (out, False)
    compile(out, "x.py", "exec")
    with pytest.raises(mod.PatchError):
        mod.patch_text("x = 1\n")


class _Arr(list):
    def __getitem__(self, i):
        return _Arr(list.__getitem__(self, j) for j in i) if isinstance(i, list) else list.__getitem__(self, i)

    def any(self):
        return any(self)


def _call(**kw):
    d = dict(dummy=False, mode="NONE", aux=False, m=1000, pad=1000, n=3, plp=False, scores=None)
    d.update(kw)
    w = types.SimpleNamespace(token_id_scores=d["scores"] or {}, uses_prompt_logprobs=_Arr([True, d["plp"]]))
    runner = types.SimpleNamespace(use_aux_hidden_state_outputs=d["aux"], prompt_logprobs_worker=w)
    batch = types.SimpleNamespace(logits_indices=types.SimpleNamespace(shape=(d["n"],)), num_tokens=d["m"],
                                  num_tokens_after_padding=d["pad"], idx_mapping_np=[1])
    P.arm(runner, types.SimpleNamespace(cg_mode=types.SimpleNamespace(name=d["mode"])), batch, d["dummy"])
    return P.armed()


def test_arm_rules():
    assert _call()
    for off in (dict(dummy=True), dict(mode="FULL"), dict(mode="PIECEWISE"), dict(aux=True), dict(m=100, pad=100),
                dict(pad=1024), dict(n=501), dict(plp=True), dict(scores={"r": 1})):
        assert not _call(**off), off
        assert _call()
    P.ROWS = None


def test_rows_match_full():
    torch = pytest.importorskip("torch")
    x, w = torch.randn(600, 8), torch.randn(5, 8)
    full = torch.nn.functional.linear(x, w)
    P.ROWS, P.M = torch.tensor([3, 599]), 600
    try:
        out = P.rows_linear_impl(x, w)
        assert torch.allclose(out[[3, 599]], full[[3, 599]]) and out[[0, 1, 598]].abs().sum() == 0
        with pytest.raises(RuntimeError):
            P.rows_linear_impl(x[:10], w)
    finally:
        P.ROWS = None
    assert torch.allclose(P.rows_linear_impl(x, w), full)


def test_attention_work_table_tail():
    pytest.importorskip("torch")
    from g4bench.patches import prefill_attn_g4 as A4

    p = A4.Plan(1500, 1200, A4.Rest(1, 11, 11), (1, 2, 3), (1200, 65, 224), (11, 1211, 1276))
    full = p.work(2, 64, "cpu")[0].view(-1, 2).tolist()
    tail = p.tail().work(2, 64, "cpu")[0].view(-1, 2).tolist()
    last = {r: max(mb for q, mb in full if q == r) for r in (1, 2, 3)}
    assert all(t in full for t in tail)
    assert [t for t in tail if t[0] == 2] == [t for t in full if t[0] == 2]  # 65 rows: a verify window, kept whole
    for r, t in ((1, 1200), (3, 224)):
        assert [mb for q, mb in tail if q == r] == list(range(last[r], (t - 1) * 2 // 64 - 1, -1))
