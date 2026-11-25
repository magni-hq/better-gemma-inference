"""Image patch ``last_layer_tail``: the target's last decoder layer computes only the rows something reads.

Target: ``vllm/model_executor/models/gemma4.py`` (vLLM v0.33.0). This file is ALSO the runtime (loaded by path, only with
``G4_LAST_LAYER_TAIL=1``); ``last_layer_tail_arm`` is the matching model_runner.py edit.

Why (D-159): after the last layer's KV write, a prompt row that is not sampled from has no reader: the LM head and the
MTP draft (mtp_draft_prefill_last) take the logits rows only. Its query attention, o_proj and MLP are 1/48 of the prefill.
Each earlier layer feeds the next one's K/V, so only this layer can be cut.

``arm`` (once per step, before the forward) stores ``input_batch.logits_indices`` when the step runs eagerly (no CUDA
graph: more rows than the largest capture), no request asks for prompt logprobs, no aux hidden states, at most half of
the rows are read. Then, in the last layer only:
  * ``prefill_attn_g4`` drops the work items (row blocks) of every prompt of more than ``MIN_T`` rows but the last block;
    KV for all rows is written as before. Requests of up to MIN_T rows (decode / verify windows) are complete.
  * ``o_proj`` and the MLP (fused_mlp's gate_up op + down_proj) run on the logits rows; the other rows are zero and
    unread. Not armed, or capturing: the full rows with the same kernels.
Exact up to the BF16 rounding of a GEMM with another M, as any change of batch composition.
"""

from __future__ import annotations

import logging
import pathlib

NAME = "last_layer_tail"
MODULE = "vllm"
RELPATH = "model_executor/models/gemma4.py"
MARKER = "# g4bench:last_layer_tail"
ENV = "G4_LAST_LAYER_TAIL"
RUNTIME_PATH = str(pathlib.Path(__file__).resolve())
RUNTIME_MODULE = "g4patch_runtime_last_layer_tail"
MIN_M, MIN_T = 512, 128

HELPER_TEMPLATE = '''\
{marker} (g4inference-optimization-lab image patch): None unless {env}=1.
_G4_LLT = []


def _g4_llt():
    if not _G4_LLT:
        import os

        mod = None
        if os.environ.get("{env}", "").strip() == "1":
            import importlib.util
            import sys

            mod = sys.modules.get("{modname}")
            if mod is None:
                spec = importlib.util.spec_from_file_location("{modname}", {runtime!r})
                mod = importlib.util.module_from_spec(spec)
                sys.modules["{modname}"] = mod
                spec.loader.exec_module(mod)
        _G4_LLT.append(mod)
    return _G4_LLT[0]


'''
CLASS_ANCHOR = "class Gemma4DecoderLayer(nn.Module):\n"
OPROJ_ANCHOR = "        output, _ = self.o_proj(attn_output)\n"
OPROJ_NEW = f"""\
        if getattr(self, "_g4_tail", False):  {MARKER}
            return torch.ops.g4llt.rows_linear(attn_output, self.o_proj.weight)
""" + OPROJ_ANCHOR
INIT_ANCHOR = '        self.register_buffer("layer_scalar", torch.ones(1))\n'
INIT_NEW = INIT_ANCHOR + f"""\
        self._g4_tail = False  {MARKER}
        if _g4_llt() is not None and layer_idx == config.num_hidden_layers - 1:
            self._g4_tail = _g4_llt().attach(self, prefix)
"""
MLP_ANCHOR = "        hidden_states = self.mlp(hidden_states)\n"
MLP_NEW = f"""\
        if self._g4_tail:  {MARKER}
            hidden_states = torch.ops.g4llt.rows_mlp(
                hidden_states,
                self.mlp.gate_up_proj.weight,
                self.mlp.down_proj.weight,
            )
        else:
            hidden_states = self.mlp(hidden_states)
"""


class PatchError(RuntimeError):
    pass


def edits(runtime_path: str = RUNTIME_PATH) -> tuple[tuple[str, str], ...]:
    helper = HELPER_TEMPLATE.format(marker=MARKER, env=ENV, modname=RUNTIME_MODULE, runtime=runtime_path)
    return ((CLASS_ANCHOR, helper + CLASS_ANCHOR), (OPROJ_ANCHOR, OPROJ_NEW), (INIT_ANCHOR, INIT_NEW),
            (MLP_ANCHOR, MLP_NEW))


def patch_text(src: str, runtime_path: str = RUNTIME_PATH) -> tuple[str, bool]:
    """Return (patched source, changed). Idempotent; raises PatchError unless each anchor occurs exactly once."""
    eds = edits(runtime_path)
    if MARKER in src:
        for _, new in eds:
            if src.count(new) != 1:
                raise PatchError(f"{NAME}: file carries the marker but a patched block is missing or duplicated")
        return src, False
    out = src
    for anchor, new in eds:
        n = out.count(anchor)
        if n != 1:
            raise PatchError(f"{NAME}: anchor found {n} times (expected exactly 1):\n{anchor}")
        out = out.replace(anchor, new, 1)
    return out, True


# ------------------------------------------------------------------------------------------------------ runtime
torch = F = None
if __name__ != "g4patch_" + NAME:  # apply.py (image build) only needs patch_text
    try:
        import torch
        import torch.nn.functional as F
    except Exception:  # noqa: BLE001
        torch = F = None

logger = logging.getLogger("vllm.g4patch." + NAME)
ROWS = None          # device row indices to keep this step, or None: full rows
M = 0                # rows of the armed step
STEPS = [0, 0]       # armed steps, rows skipped
_FMLP = []


def armed() -> bool:
    return ROWS is not None


def arm(runner, batch_desc, input_batch, dummy_run: bool) -> None:
    """Called by the patched execute_model before every forward."""
    global ROWS, M
    ROWS = None
    if dummy_run or batch_desc.cg_mode.name != "NONE" or runner.use_aux_hidden_state_outputs:
        return
    idx, m = input_batch.logits_indices, int(input_batch.num_tokens)
    w = runner.prompt_logprobs_worker
    if w is None or idx is None or m < MIN_M or m != int(input_batch.num_tokens_after_padding):
        return
    if w.token_id_scores or bool(w.uses_prompt_logprobs[input_batch.idx_mapping_np].any()):
        return
    if 2 * int(idx.shape[0]) > m:
        return
    ROWS, M = idx, m
    STEPS[0] += 1
    STEPS[1] += m - int(idx.shape[0])
    if STEPS[0] in (1, 10, 100) or STEPS[0] % 1000 == 0:
        logger.info("%s: %d steps, %d rows skipped (last: %d of %d read)", NAME, *STEPS, int(idx.shape[0]), m)


def _scatter(x2, fn, width: int):
    """fn on the armed rows (zeros elsewhere), or on all rows."""
    if ROWS is None or (x2.is_cuda and torch.cuda.is_current_stream_capturing()):
        return fn(x2)
    if x2.shape[0] != M:
        raise RuntimeError(f"{NAME}: armed for {M} rows, got {x2.shape[0]}")
    out = x2.new_zeros(M, width)
    out[ROWS] = fn(x2[ROWS])
    return out


def rows_linear_impl(x, w):
    out = _scatter(x.reshape(-1, x.shape[-1]), lambda y: F.linear(y, w), w.shape[0])
    return out.view(*x.shape[:-1], w.shape[0])


def rows_mlp_impl(x, w_gu, w_down):
    gate_up = _FMLP[0].gate_up_act_impl
    out = _scatter(x.reshape(-1, x.shape[-1]), lambda y: F.linear(gate_up(y, w_gu), w_down), w_down.shape[0])
    return out.view(*x.shape[:-1], w_down.shape[0])


def get_ops():
    ns = torch.ops.g4llt
    if hasattr(ns, "rows_linear"):
        return

    @torch.library.custom_op("g4llt::rows_linear", mutates_args=(), schema="(Tensor x, Tensor w) -> Tensor")
    def _lin(x, w):
        return rows_linear_impl(x, w)

    @torch.library.custom_op("g4llt::rows_mlp", mutates_args=(),
                             schema="(Tensor x, Tensor w_gu, Tensor w_down) -> Tensor")
    def _mlp(x, w_gu, w_down):
        return rows_mlp_impl(x, w_gu, w_down)

    _lin.register_fake(lambda x, w: x.new_empty(*x.shape[:-1], w.shape[0]))
    _mlp.register_fake(lambda x, w_gu, w_down: x.new_empty(*x.shape[:-1], w_down.shape[0]))


def attach(layer, prefix: str) -> bool:
    """Only a target layer already on the fused MLP (BF16, sm_120, unquantized), without bias / MoE."""
    import sys

    fm = sys.modules.get("g4patch_runtime_fused_mlp")
    if fm is None or not getattr(layer.mlp, "_g4_fmlp", False) or layer.enable_moe_block:
        logger.warning("%s: %s not on fused_mlp; upstream last layer kept", NAME, prefix)
        return False
    if getattr(layer.self_attn.o_proj, "bias", None) is not None or \
            getattr(layer.mlp.down_proj, "bias", None) is not None:
        return False
    get_ops()
    _FMLP[:] = [fm]
    layer.self_attn._g4_tail = True
    layer.self_attn.attn.impl._g4_tail = True
    logger.info("%s: attached to %s", NAME, prefix)
    return True
