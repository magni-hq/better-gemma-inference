"""Image patches latency_trace / latency_trace_fe: anchors, idempotency, registration, env gate (CPU only)."""

import pytest

from g4bench.images import VLLM_PATCHES_EXP
from g4bench.metadata import ENV_ALLOWLIST
from g4bench.patches import apply as A
from g4bench.patches import latency_trace as P
from g4bench.patches import latency_trace_fe as F

CORE = f'''\
import queue


class EngineCoreProc:
    def __init__(self):
{P.ANCHOR}        self.ready = True
'''
FE = f'''\
class AsyncLLM:
    def __init__(self):
{F.ANCHOR}        self.ready = True
'''


@pytest.mark.parametrize("mod,src", [(P, CORE), (F, FE)])
def test_patch_applies_once_and_is_idempotent(mod, src):
    out, changed = mod.patch_text(src)
    assert changed and out.count(mod.MARKER) == 1
    assert mod.patch_text(out) == (out, False)
    compile(out, "m.py", "exec")
    with pytest.raises(mod.PatchError):
        mod.patch_text(src.replace(mod.ANCHOR, "        pass\n"))


def test_registered_and_gated():
    assert {"latency_trace", "latency_trace_fe"} <= set(A.KNOWN) & set(VLLM_PATCHES_EXP)
    assert P.ENV in ENV_ALLOWLIST and A.load_patch("latency_trace_fe").RELPATH == "v1/engine/async_llm.py"


def test_unset_env_is_inert(monkeypatch):
    monkeypatch.delenv(P.ENV, raising=False)
    ns: dict = {}
    exec(F.patch_text(FE)[0], ns)
    assert ns["AsyncLLM"]().ready
