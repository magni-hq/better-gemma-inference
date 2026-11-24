"""Image patch step_timing: anchors, idempotency, registration (CPU only)."""

import pytest

from g4bench.images import VLLM_PATCHES_EXP
from g4bench.metadata import ENV_ALLOWLIST
from g4bench.patches import apply as A
from g4bench.patches import step_timing as P

# Stand-in for the anchored regions of vLLM v0.33.0 worker/gpu/model_runner.py (verbatim anchor lines).
UPSTREAM = '''\
class LoRAModelRunnerMixin:
    pass


class GPUModelRunner(LoRAModelRunnerMixin):
    def execute_model(self, scheduler_output, dummy_run=False):
        if not dummy_run:
            # Update the request states.
            self.update_pp_decode_requests()
        return None

    def sample_tokens(self, grammar_output):
        async_output = object()
        ec_connector_output = None
        model_runner_output = type("O", (), {})()
        if self.speculator is not None:
            spec_hidden_states = get_drafter_hidden_states(
                self.model, draft_hidden_states
            )
        model_runner_output.ec_connector_output = ec_connector_output

        return async_output

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return None
'''


def test_patch_applies_once_and_is_idempotent():
    out, changed = P.patch_text(UPSTREAM)
    assert changed and out.count(P.MARKER) == 4
    assert P.patch_text(out) == (out, False)
    compile(out, "model_runner.py", "exec")


def test_missing_anchor_raises():
    with pytest.raises(P.PatchError):
        P.patch_text(UPSTREAM.replace("        return async_output\n", "        return None\n"))


def test_registered_and_gated():
    assert "step_timing" in A.KNOWN and VLLM_PATCHES_EXP[-1] == "step_timing"
    assert {"G4_STEP_TIMING", "G4_STEP_TIMING_EVERY"} <= set(ENV_ALLOWLIST)


def test_unset_env_is_inert(monkeypatch):
    monkeypatch.delenv("G4_STEP_TIMING", raising=False)
    out, _ = P.patch_text(UPSTREAM)
    ns: dict = {"DraftTokenIds": object}
    exec(out, ns)
    ns["_g4_st_hook"]("start", None, None)
    assert ns["_G4_ST"] == [None]
