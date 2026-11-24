"""Image patch ``latency_trace`` (measurement only): where the time goes between a finished request's last token
leaving the engine core and the next request entering it, and what the host does in a step.

Two text hooks load this file's runtime, only when ``G4_LATENCY_TRACE`` is set (unset: upstream):
  * ``latency_trace``    ``v1/engine/core.py``, EngineCoreProc.__init__ (engine core process)
  * ``latency_trace_fe`` ``v1/engine/async_llm.py``, AsyncLLM.__init__ (API server process)
The runtime wraps methods and stamps ``time.monotonic`` (one clock for every process of the container):
  core      step start, schedule() done, forward launch, tokens on the host, outputs queued, end of the drafter on the GPU
            (a blocking event behind it, waited for in a thread), output thread get / encoded / sent (steps that finish a
            request), request decode start, preprocessed, pulled by the busy loop, scheduled, GC pauses
  frontend  outputs received / decoded / processed (finishes), last chunks written to the socket, TCP accept, first
            bytes, headers, body complete, ASGI start, tokenization, request sent to the core, first token chunk written
Events are buffered and logged by a daemon thread every 2 s as ``g4bench latency_trace: {json}`` lines
(``kernels/trace_arrivals.py`` reads them).
"""

from __future__ import annotations

import pathlib

NAME = "latency_trace"
MODULE = "vllm"
RELPATH = "v1/engine/core.py"  # relative to the vllm package directory
MARKER = "# g4bench:latency_trace"
ENV = "G4_LATENCY_TRACE"
RUNTIME_PATH = str(pathlib.Path(__file__).resolve())

ANCHOR = "        self.input_queue = queue.Queue[tuple[EngineCoreRequestType, Any]]()\n"
HOOK_TEMPLATE = '''\
        import os as _g4_os  {marker} (measurement only; unset {env}: upstream)

        if _g4_os.environ.get("{env}", "").strip():
            import importlib.util as _g4_iu

            _g4_spec = _g4_iu.spec_from_file_location("g4patch_runtime_latency_trace", {runtime!r})
            _g4_mod = _g4_iu.module_from_spec(_g4_spec)
            _g4_spec.loader.exec_module(_g4_mod)
            _g4_mod.install("{role}")
'''


class PatchError(RuntimeError):
    pass


def hook(role: str, runtime_path: str) -> str:
    return HOOK_TEMPLATE.format(marker=MARKER, env=ENV, runtime=runtime_path, role=role)


def apply_hook(src: str, anchor: str, role: str, runtime_path: str) -> tuple[str, bool]:
    new = hook(role, runtime_path) + anchor
    if MARKER in src:
        if src.count(new) != 1:
            raise PatchError("latency_trace: file carries the marker but the patched block is missing or duplicated")
        return src, False
    n = src.count(anchor)
    if n != 1:
        raise PatchError(f"latency_trace: anchor found {n} times (expected exactly 1):\n{anchor}")
    return src.replace(anchor, new, 1), True


def patch_text(src: str, runtime_path: str = RUNTIME_PATH) -> tuple[str, bool]:
    """Return (patched source, changed). Idempotent; raises PatchError on any anchor mismatch."""
    return apply_hook(src, ANCHOR, "core", runtime_path)


# --------------------------------------------------------------------------------------------------- runtime
class Sink:
    """Buffered events, written by a daemon thread."""

    def __init__(self, role: str):
        import logging
        import threading

        self.role, self.ev = role, []
        self.log = logging.getLogger("vllm.g4bench.latency_trace")
        threading.Thread(target=self._run, daemon=True, name="g4-latency-trace").start()

    def add(self, kind: str, *data) -> None:
        self.ev.append((kind, *data))

    def _run(self) -> None:
        import json
        import time

        while True:
            time.sleep(2.0)
            out, self.ev = self.ev, []
            for i in range(0, len(out), 40):
                self.log.info("g4bench latency_trace: %s", json.dumps({"p": self.role, "ev": out[i:i + 40]},
                                                                     separators=(",", ":")))


def _gc_hook(sink) -> None:
    import gc
    import time

    t = [0.0]

    def cb(phase, info):
        if phase == "start":
            t[0] = time.monotonic()
        else:
            d = time.monotonic() - t[0]
            if d > 0.0005:
                sink.add("G", round(t[0], 6), round(d * 1e3, 3), info.get("generation"))

    gc.callbacks.append(cb)


def install(role: str) -> None:
    import logging

    try:
        sink = Sink(role)
        _gc_hook(sink)
        (install_core if role == "core" else install_frontend)(sink)
    except Exception as e:  # noqa: BLE001 - never break serving
        logging.getLogger("vllm.g4bench.latency_trace").warning("latency_trace: not installed (%r)", e)


def install_core(sink) -> None:
    import queue
    import threading
    import time
    from collections import deque

    import vllm.v1.engine.core as C
    from vllm.v1.serial_utils import MsgpackDecoder

    now = time.monotonic
    P, E = C.EngineCoreProc, C.EngineCore
    st: dict = {"step": None, "dec": 0.0, "out": None}
    arr: dict = {}  # request id -> [decode start, preprocess start, preprocess end, pulled]
    puts: deque = deque()
    gpuq: queue.Queue = queue.Queue()

    def gpu_wait():
        while True:
            rec, ev = gpuq.get()
            try:
                ev.synchronize()
                rec[6] = round(now(), 6)
            except Exception:  # noqa: BLE001
                pass
            sink.add("S", *rec)

    dec0 = MsgpackDecoder.decode

    def decode(self, bufs):
        st["dec"] = now()
        return dec0(self, bufs)

    pre0 = E.preprocess_add_request

    def preprocess(self, request):
        t = now()
        r = pre0(self, request)
        arr[request.request_id] = [st["dec"], t, now(), 0.0]
        return r

    add0 = E.add_request

    def add_request(self, request, *a, **k):
        v = arr.get(request.request_id)
        if v is not None:
            v[3] = now()
        return add0(self, request, *a, **k)

    def attach(core):
        step0, sched0, upd0 = core.step_fn, core.scheduler.schedule, core.scheduler.update_from_output

        def schedule(*a, **k):
            r = sched0(*a, **k)
            t = now()
            rec = st["step"]
            if rec is not None:
                rec[1] = round(t, 6)
                rec[8] = len(r.scheduled_new_reqs)
                rec[7] = len(r.num_scheduled_tokens)
            for q in r.scheduled_new_reqs:
                v = arr.pop(q.req_id, None)
                if v is not None:
                    sink.add("A", q.req_id, *(round(x, 6) for x in v), round(t, 6))
            return r

        def update(*a, **k):
            if st["step"] is not None:
                st["step"][3] = round(now(), 6)
            return upd0(*a, **k)

        def step():
            # [start, scheduled, forward launch, tokens on host, outputs ready, drafter queued, drafter end, reqs, new]
            rec = st["step"] = [round(now(), 6), 0, 0, 0, 0, 0, 0, 0, 0]
            r = step0()
            rec[4] = round(now(), 6)
            if r[1]:
                import torch

                ev = torch.cuda.Event(blocking=True)
                ev.record()
                rec[5] = round(now(), 6)
                gpuq.put((rec, ev))
            st["step"] = None
            return r

        core.scheduler.schedule, core.scheduler.update_from_output, core.step_fn = schedule, update, step
        w = core.model_executor.driver_worker
        runner = None
        for _ in range(4):
            runner = getattr(w, "model_runner", None)
            if runner is not None:
                break
            w = getattr(w, "worker", None)
        timing = runner.step_timing
        fs0 = timing.forward_start

        def forward_start(*a, **k):
            rec = st["step"]
            if rec is not None and not rec[2]:
                rec[2] = round(now(), 6)
            return fs0(*a, **k)

        timing.forward_start = forward_start
        oq = core.output_queue
        put0, get0 = oq.put_nowait, oq.get

        def put_nowait(x):
            puts.append(now())
            put0(x)

        def get(*a, **k):
            x = get0(*a, **k)
            t = now()
            st["out"] = None
            tp = puts.popleft() if puts else 0.0
            if isinstance(x, tuple):
                fin = [o.request_id for o in x[1].outputs if o.finish_reason is not None]
                st["out"] = [round(tp, 6), round(t, 6), fin, len(x[1].outputs)]
            return x

        oq.put_nowait, oq.get = put_nowait, get
        threading.Thread(target=gpu_wait, daemon=True).start()

    pes0 = P._process_engine_step

    def process_engine_step(self):
        if not getattr(self, "_g4_lt", False):
            self._g4_lt = True
            try:
                attach(self)
            except Exception as e:  # noqa: BLE001
                sink.log.warning("latency_trace: core attach failed (%r)", e)
        return pes0(self)

    send0 = P._send_msg_tracking_payload

    def send(socket, buffers):
        t = now()
        inline = getattr(C, "_G4_INLINE_OUT", None)  # core_inline_send: sent by the busy loop itself
        r = send0(socket, buffers)
        o = st["out"]
        if inline:
            outs = inline.pop()
            o = [round(t, 6), round(t, 6), [x.request_id for x in outs.outputs if x.finish_reason is not None],
                 len(outs.outputs)]
        if o is not None:
            sink.add("O", o[0], o[1], round(t, 6), round(now(), 6), o[2], o[3])
        return r

    MsgpackDecoder.decode = decode
    E.preprocess_add_request = preprocess
    E.add_request = add_request
    P._process_engine_step = process_engine_step
    P._send_msg_tracking_payload = staticmethod(send)


def install_frontend(sink) -> None:
    import contextvars
    import os
    import time

    from uvicorn.protocols.http import httptools_impl as H
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
    from vllm.renderers.base import BaseRenderer
    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core_client import AsyncMPClient
    from vllm.v1.engine.input_processor import InputProcessor
    from vllm.v1.engine.output_processor import OutputProcessor
    from vllm.v1.serial_utils import MsgpackDecoder

    now = time.monotonic
    pid = os.getpid()
    cur: contextvars.ContextVar = contextvars.ContextVar("g4_lt", default=None)
    fin: dict = {}  # request id -> [decode start, decode end, process start, process end]

    Pr, Cy = H.HttpToolsProtocol, H.RequestResponseCycle
    cm0, dr0, hc0, mc0 = Pr.connection_made, Pr.data_received, Pr.on_headers_complete, Pr.on_message_complete

    def connection_made(self, transport):
        self._g4 = {"conn": now()}
        return cm0(self, transport)

    def data_received(self, data):
        g = getattr(self, "_g4", None)
        if g is not None:
            g.setdefault("data", now())
        return dr0(self, data)

    def on_headers_complete(self):
        r = hc0(self)
        g = getattr(self, "_g4", None)
        if g is not None and self.cycle is not None:
            self.cycle._g4 = dict(g, hdr=now())
            g.pop("data", None)
        return r

    def on_message_complete(self):
        c = getattr(self, "cycle", None)
        if c is not None and hasattr(c, "_g4"):
            c._g4["body"] = now()
        return mc0(self)

    run0, send0 = Cy.run_asgi, Cy.send

    async def run_asgi(self, app):
        g = getattr(self, "_g4", None)
        if g is not None:
            g["asgi"] = now()
            g["w"] = []
            cur.set(g)
        return await run0(self, app)

    async def send(self, message):
        g = getattr(self, "_g4", None)
        t = now()
        r = await send0(self, message)
        if g is not None and message["type"] == "http.response.start":
            g["start"] = t
            g["start1"] = now()
        if g is not None and message["type"] == "http.response.body":
            w = g["w"]
            w.append(t)
            if len(w) == 1:
                g["first"] = t
            if len(w) > 5:
                del w[0]
            if not message.get("more_body", False) and "rid" in g:
                g["end"] = now()
                rid = g.get("rid")
                sink.add("R", rid, {k: (round(v, 6) if isinstance(v, float) else [round(x, 6) for x in v])
                                    for k, v in g.items() if k != "rid"}, [round(x, 6) for x in fin.pop(rid, ())])
        return r

    def stamp_async(cls, name, key):
        f0 = getattr(cls, name)

        async def f(*a, **k):
            g = cur.get()
            if g is not None:
                g[key + "0"] = now()
            r = await f0(*a, **k)
            if g is not None:
                g[key + "1"] = now()
            return r

        setattr(cls, name, f)

    def stamp_sync(cls, name, key):
        f0 = getattr(cls, name)

        def f(*a, **k):
            g = cur.get() or last
            g[key + "0"] = now()
            r = f0(*a, **k)
            g[key + "1"] = now()
            return r

        setattr(cls, name, f)

    last: dict = {}  # stamps from executor threads (no request context there)
    stamp_async(OpenAIServingCompletion, "create_completion", "cc")
    stamp_async(BaseRenderer, "render_prompts_async", "rp")
    stamp_async(BaseRenderer, "process_for_engine_async", "pe")
    stamp_async(AsyncLLM, "add_request", "ar")
    stamp_sync(BaseRenderer, "_tokenize_prompt", "tok")
    stamp_sync(InputProcessor, "process_inputs", "pi")
    stamp_sync(OutputProcessor, "add_request", "op")
    rc0 = BaseRenderer.render_cmpl_async

    async def render_cmpl_async(self, *a, **k):
        g = cur.get()
        if g is not None:
            g["render0"] = now()
        r = await rc0(self, *a, **k)
        if g is not None:
            g["render1"] = now()
            for k in ("tok0", "tok1"):
                if k not in g and k in last:
                    g[k] = last[k]
        return r

    ar0 = AsyncMPClient.add_request_async

    async def add_request_async(self, request):
        g = cur.get()
        if g is not None:
            g["send0"] = now()
            g["rid"] = request.request_id
        r = await ar0(self, request)
        if g is not None:
            g["send1"] = now()
        return r

    dec0 = MsgpackDecoder.decode

    def decode(self, bufs):
        t = now()
        r = dec0(self, bufs)
        if os.getpid() == pid and isinstance(r, EngineCoreOutputs):
            for o in r.outputs:
                if o.finish_reason is not None:
                    fin[o.request_id] = [t, now(), 0.0, 0.0]
        return r

    po0 = OutputProcessor.process_outputs

    def process_outputs(self, outs, *a, **k):
        t = now()
        r = po0(self, outs, *a, **k)
        for o in outs:
            if o.finish_reason is not None and o.request_id in fin:
                fin[o.request_id][2:] = [t, now()]
        return r

    Pr.connection_made, Pr.data_received = connection_made, data_received
    Pr.on_headers_complete, Pr.on_message_complete = on_headers_complete, on_message_complete
    Cy.run_asgi, Cy.send = run_asgi, send
    BaseRenderer.render_cmpl_async = render_cmpl_async
    AsyncMPClient.add_request_async = add_request_async
    MsgpackDecoder.decode = decode
    OutputProcessor.process_outputs = process_outputs
