"""Image patch ``frontend_spin``: the API server's event loop polls instead of sleeping while requests are in flight.

Between engine steps the loop sleeps in epoll; each wake-up (output received, connection accepted, request body, executor
result) costs a scheduler wake-up plus cold caches, several times per token and per request. With
``G4_FRONTEND_SPIN_MS=T`` the loop keeps a no-op callback queued while requests are in flight and for T ms after the last
one, so it polls (adaptive busy polling, one CPU core while serving). No knowledge of the client or of completions; outputs
are unchanged. Unset: upstream.

Target: ``vllm/v1/engine/async_llm.py``, AsyncLLM._run_output_handler.
"""

from __future__ import annotations

NAME = "frontend_spin"
MODULE = "vllm"
RELPATH = "v1/engine/async_llm.py"  # relative to the vllm package directory
MARKER = "# g4bench:frontend_spin"
ENV = "G4_FRONTEND_SPIN_MS"

HELPER_ANCHOR = "\n\nclass AsyncLLM(EngineClient):\n"
HELPER = f"""

{MARKER} (g4inference-optimization-lab image patch): poll instead of sleeping while requests are in flight when
# {ENV} is set. Unset: upstream.
def _g4_frontend_spin(llm) -> None:
    linger = float(os.environ.get("{ENV}", "").strip() or 0) / 1e3
    if linger <= 0:
        return
    loop = asyncio.get_running_loop()
    op = llm.output_processor
    on = [False]
    seen = [0.0]

    def spin():
        t = time.monotonic()
        if op.request_states:
            seen[0] = t
        elif t - seen[0] > linger:
            on[0] = False
            return
        loop.call_soon(spin)

    add_request = op.add_request

    def add_and_spin(*args, **kwargs):
        if not on[0]:
            on[0] = True
            seen[0] = time.monotonic()
            loop.call_soon(spin)
        return add_request(*args, **kwargs)

    op.add_request = add_and_spin


class AsyncLLM(EngineClient):
"""

START_ANCHOR = "        self.output_handler = asyncio.create_task(output_handler())\n"
START_NEW = START_ANCHOR + f"        _g4_frontend_spin(self)  {MARKER}\n"


class PatchError(RuntimeError):
    pass


def edits() -> tuple[tuple[str, str], ...]:
    return ((HELPER_ANCHOR, HELPER), (START_ANCHOR, START_NEW))


def patch_text(src: str) -> tuple[str, bool]:
    """Return (patched source, changed). Idempotent; raises PatchError unless each anchor occurs exactly once."""
    eds = edits()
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
