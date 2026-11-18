"""Image patch max3d_qlen (D-079): anchor, idempotency, env default, and the prefill_attn_g4 runtime threshold."""

import pytest

from g4bench.patches import max3d_qlen as P

UPSTREAM = (
    "float8_info = torch.finfo(current_platform.fp8_dtype())\n"
    "# Longest per-request query (e.g. 1 + num_speculative_tokens) run by split-K.\n"
    "MAX_3D_QUERY_LEN = 8\n\n\n@triton.jit\n"
)


def _value(src: str, env: dict) -> int:
    line = next(l for l in src.splitlines() if l.startswith("MAX_3D_QUERY_LEN"))
    import os

    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        ns: dict = {}
        exec(line, ns)  # noqa: S102 - the patched line only
        return ns["MAX_3D_QUERY_LEN"]
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_patch_is_idempotent_and_env_driven(monkeypatch):
    monkeypatch.delenv(P.ENV, raising=False)
    out, changed = P.patch_text(UPSTREAM)
    assert changed and P.MARKER in out
    assert P.patch_text(out) == (out, False)
    assert _value(out, {}) == 8
    assert _value(out, {P.ENV: "16"}) == 16
    compile(out.replace("@triton.jit\n", ""), "x", "exec")


def test_anchor_must_be_unique():
    with pytest.raises(P.PatchError):
        P.patch_text(UPSTREAM.replace("MAX_3D_QUERY_LEN = 8\n", ""))
    with pytest.raises(P.PatchError):
        P.patch_text(UPSTREAM + "MAX_3D_QUERY_LEN = 8\n")


def test_prefill_runtime_threshold(monkeypatch):
    import importlib

    from g4bench.patches import prefill_attn_g4 as G

    monkeypatch.setenv("G4_PREFILL_ATTN_MIN_Q", "16")
    G = importlib.reload(G)
    try:
        assert G.RUNTIME_MIN_Q == 16
        # one verify request of q_len 11: below the runtime threshold -> upstream (None)
        assert G.plan_from_query_start_loc([0, 11], 1, 11, 11) is None
        # verify q_len 11 then a 1024-token prefill: only the prefill goes to the custom kernel
        p = G.plan_from_query_start_loc([0, 11, 1035], 2, 1035, 1024)
        assert p.pf_reqs == (1,) and p.rest.num_reqs == 1 and p.rest.max_query_len == 11
    finally:
        monkeypatch.delenv("G4_PREFILL_ATTN_MIN_Q")
        importlib.reload(G)
