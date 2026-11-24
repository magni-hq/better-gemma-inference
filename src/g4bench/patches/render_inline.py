"""Image patch ``render_inline``: tokenize short prompts on the API server's event loop instead of a worker thread.

vLLM v0.33.0 tokenizes every prompt in a thread pool. With the fastokens encoder (hybrid_tokenizer) a 1K-token prompt
encodes in 0.06 ms, but about 1.5 ms pass between the request reaching the renderer and the ids being there (D-146).
``G4_RENDER_INLINE_CHARS=N`` calls the same ``_tokenize_prompt`` directly for text prompts of up to N
characters; longer ones use the pool as upstream. Ids are identical. Meant for a fast encoder: the event loop is blocked
for the encode. Unset: upstream.

Target: ``vllm/renderers/base.py``, BaseRenderer.__init__ (where the pooled call is created).
"""

from __future__ import annotations

NAME = "render_inline"
MODULE = "vllm"
RELPATH = "renderers/base.py"  # relative to the vllm package directory
MARKER = "# g4bench:render_inline"
ENV = "G4_RENDER_INLINE_CHARS"

ANCHOR = """\
        self._tokenize_prompt_async = make_async(
            self._tokenize_prompt, executor=self._executor
        )
"""
NEW = ANCHOR + f"""\
        {MARKER} (g4inference-optimization-lab image patch): short prompts are tokenized on the event loop when
        # {ENV} is set. Unset: upstream.
        import os as _g4_os

        _g4_max = int(_g4_os.environ.get("{ENV}", "").strip() or 0)
        if _g4_max > 0:
            _g4_pool = self._tokenize_prompt_async

            async def _g4_tokenize(prompt, params):
                text = prompt.get("prompt")
                if isinstance(text, str) and len(text) <= _g4_max:
                    return self._tokenize_prompt(prompt, params)
                return await _g4_pool(prompt, params)

            self._tokenize_prompt_async = _g4_tokenize
"""


class PatchError(RuntimeError):
    pass


def patch_text(src: str) -> tuple[str, bool]:
    """Return (patched source, changed). Idempotent; raises PatchError unless the anchor occurs exactly once."""
    if MARKER in src:
        if src.count(NEW) != 1:
            raise PatchError(f"{NAME}: file carries the marker but the patched block is missing or duplicated")
        return src, False
    n = src.count(ANCHOR)
    if n != 1:
        raise PatchError(f"{NAME}: anchor found {n} times (expected exactly 1):\n{ANCHOR}")
    return src.replace(ANCHOR, NEW, 1), True
