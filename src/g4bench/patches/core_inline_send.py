"""Image patch ``core_inline_send``: the engine-core busy loop sends a step's outputs itself.

vLLM v0.33.0 queues each step's outputs for an output thread and goes straight on to schedule and prepare the next step
in Python, so the thread competes with it for the GIL: measured 0.45 ms (1K x 4) to 0.9 ms (1K x 16) until it has the
outputs (p90 0.66 / 1.2), although encoding and sending them takes 0.07 ms (D-146). With ``G4_CORE_INLINE_SEND=1`` the
busy loop encodes and sends when the output thread is idle and has nothing queued; otherwise it queues as upstream, so
the order on the socket is unchanged. Both threads use the socket and the encoder under one lock. Every token of every
stream leaves earlier; outputs are unchanged. Unset: the queue is upstream's and the busy loop puts as upstream.

Target: ``vllm/v1/engine/core.py`` (2860 lines): the output queue of EngineCoreProc.__init__, process_output_sockets
(registers its sockets) and _process_engine_step. The anchors are disjoint from admit_wait's, late_sched's and
latency_trace's.
"""

from __future__ import annotations

NAME = "core_inline_send"
MODULE = "vllm"
RELPATH = "v1/engine/core.py"  # relative to the vllm package directory
MARKER = "# g4bench:core_inline_send"
ENV = "G4_CORE_INLINE_SEND"

HELPER_ANCHOR = "\n\nclass EngineShutdownState(IntEnum):\n"
HELPER = f"""

{MARKER} (g4inference-optimization-lab image patch): with {ENV}=1 the busy loop sends outputs itself when the
# output thread is idle. Unset: upstream.
_G4_INLINE_OUT: list = []  # outputs of the inline send in progress (read by latency_trace)


class _G4OutputQueue(queue.Queue):
    # Output queue whose single consumer holds iolock from each get() until its next get().

    def __init__(self):
        super().__init__()
        self.iolock = threading.Lock()
        self.io = None  # (sockets, encoder, engine_index) of the output thread
        self._held = False

    def get(self, *args, **kwargs):
        if self._held:
            self._held = False
            self.task_done()
            self.iolock.release()
        item = super().get(*args, **kwargs)
        self.iolock.acquire()
        self._held = True
        return item


def _g4_ois_queue(upstream):
    import os

    return _G4OutputQueue() if os.environ.get("{ENV}", "").strip() == "1" else upstream


def _g4_ois_attach(q, sockets, encoder, engine_index):
    if isinstance(q, _G4OutputQueue):
        q.io = (sockets, encoder, engine_index)


def _g4_ois_put(core, output):
    q = core.output_queue
    if (
        isinstance(q, _G4OutputQueue)
        and q.io is not None
        and output[0] >= 0
        and q.unfinished_tasks == 0
        and q.iolock.acquire(blocking=False)
    ):
        try:
            if q.unfinished_tasks == 0:  # nothing queued, and the output thread has sent its last item
                sockets, encoder, engine_index = q.io
                client_index, outputs = output
                outputs.engine_index = engine_index
                _G4_INLINE_OUT[:] = [outputs]
                core._send_msg_tracking_payload(sockets[client_index], encoder.encode(outputs))
                return
        finally:
            _G4_INLINE_OUT.clear()
            q.iolock.release()
    q.put_nowait(output)


class EngineShutdownState(IntEnum):
"""

QUEUE_ANCHOR = "        self.output_queue = queue.Queue[tuple[int, EngineCoreOutputs] | bytes]()\n"
QUEUE_NEW = QUEUE_ANCHOR + f"        self.output_queue = _g4_ois_queue(self.output_queue)  {MARKER}\n"
ATTACH_ANCHOR = "            max_reuse_bufs = len(sockets) + 1\n"
ATTACH_NEW = ATTACH_ANCHOR + f"            _g4_ois_attach(self.output_queue, sockets, encoder, engine_index)  {MARKER}\n"
PUT_ANCHOR = """\
        for output in outputs.items() if outputs else ():
            self.output_queue.put_nowait(output)
"""
PUT_NEW = f"""\
        for output in outputs.items() if outputs else ():
            _g4_ois_put(self, output)  {MARKER}
"""


class PatchError(RuntimeError):
    pass


def edits() -> tuple[tuple[str, str], ...]:
    return ((HELPER_ANCHOR, HELPER), (QUEUE_ANCHOR, QUEUE_NEW), (ATTACH_ANCHOR, ATTACH_NEW), (PUT_ANCHOR, PUT_NEW))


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
