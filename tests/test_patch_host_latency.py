"""Image patches core_inline_send / render_inline / frontend_spin (D-146): anchors, gates, behaviour (CPU only)."""

import asyncio
import os
import queue
import threading
import time
import types
from enum import IntEnum

import pytest

from g4bench.images import VLLM_PATCHES_EXP
from g4bench.metadata import ENV_ALLOWLIST
from g4bench.patches import apply as A
from g4bench.patches import core_inline_send as C
from g4bench.patches import frontend_spin as F
from g4bench.patches import render_inline as R

CORE = f'''\
class EngineCoreProc:
    def __init__(self):
{C.QUEUE_ANCHOR}
    def process_output_sockets(self, sockets, encoder, engine_index):
        if True:
{C.ATTACH_ANCHOR}            while True:
                output = self.output_queue.get()
                if output == b"dead":
                    break
                sockets[output[0]].append(("thread", encoder.encode(output[1])))

    def _process_engine_step(self, outputs):
{C.PUT_ANCHOR}
    def _send_msg_tracking_payload(self, socket, buffers):
        socket.append(("inline", buffers))
{C.HELPER_ANCHOR}    RUNNING = 0
'''
RENDER = f'''\
def make_async(f, executor=None):
    async def g(*a):
        return ("pool", f(*a))

    return g


class BaseRenderer:
    _executor = None

    def __init__(self):
{R.ANCHOR}
    def _tokenize_prompt(self, prompt, params):
        return len(prompt["prompt"])
'''
FE = f'''\
import asyncio
import os
import time


class EngineClient:
    pass
{F.HELPER_ANCHOR}    def __init__(self, op):
        self.output_processor = op

    def _run_output_handler(self):
        async def output_handler():
            pass

{F.START_ANCHOR}'''


@pytest.mark.parametrize("mod,src", [(C, CORE), (R, RENDER), (F, FE)])
def test_patch_applies_once_and_is_idempotent(mod, src):
    out, changed = mod.patch_text(src)
    assert changed and mod.patch_text(out) == (out, False)
    compile(out, "m.py", "exec")
    with pytest.raises(mod.PatchError):
        mod.patch_text("x = 1\n")


def test_registered():
    names = {"core_inline_send", "render_inline", "frontend_spin"}
    assert names <= set(A.KNOWN) & set(VLLM_PATCHES_EXP) and {C.ENV, R.ENV, F.ENV} <= set(ENV_ALLOWLIST)


def core_ns():
    ns = {"queue": queue, "threading": threading, "IntEnum": IntEnum, "EngineCoreOutputs": object}
    exec(C.patch_text(CORE)[0], ns)
    return ns


def make_proc(ns):
    core = ns["EngineCoreProc"]()
    sock: list = []
    enc = types.SimpleNamespace(encode=lambda o: o.x)
    t = threading.Thread(target=core.process_output_sockets, args=({0: sock}, enc, 0), daemon=True)
    t.start()
    while getattr(core.output_queue, "io", 1) is None:
        time.sleep(0.001)
    return core, sock, t


def test_inline_send_keeps_order(monkeypatch):
    monkeypatch.setenv(C.ENV, "1")
    core, sock, t = make_proc(core_ns())
    for i in range(300):
        out = (0, types.SimpleNamespace(x=i, engine_index=None))
        if i % 7 == 3:
            core.output_queue.put_nowait(out)  # another thread's output goes through the queue
        else:
            core._process_engine_step({0: out[1]})
    core.output_queue.put_nowait(b"dead")
    t.join(5)
    assert [x for _, x in sock] == list(range(300)) and {k for k, _ in sock} == {"inline", "thread"}


def test_inline_send_unset_is_upstream(monkeypatch):
    monkeypatch.delenv(C.ENV, raising=False)
    core, sock, t = make_proc(core_ns())
    assert type(core.output_queue) is queue.Queue
    core._process_engine_step({0: types.SimpleNamespace(x=1)})
    core.output_queue.put_nowait(b"dead")
    t.join(5)
    assert sock == [("thread", 1)]


@pytest.mark.parametrize("limit,expect", [(None, ("pool", 5)), ("4", ("pool", 5)), ("5", 5)])
def test_render_inline_gate(monkeypatch, limit, expect):
    monkeypatch.delenv(R.ENV, raising=False)
    if limit:
        monkeypatch.setenv(R.ENV, limit)
    ns: dict = {}
    exec(R.patch_text(RENDER)[0], ns)
    r = ns["BaseRenderer"]()
    assert asyncio.run(r._tokenize_prompt_async({"prompt": "abcde"}, None)) == expect


@pytest.mark.parametrize("ms,polls", [(None, False), ("5", True)])
def test_frontend_spin(monkeypatch, ms, polls):
    monkeypatch.delenv(F.ENV, raising=False)
    if ms:
        monkeypatch.setenv(F.ENV, ms)
    ns: dict = {"os": os}
    exec(F.patch_text(FE)[0], ns)

    async def main():
        op = types.SimpleNamespace(request_states={}, add_request=lambda r: op.request_states.update({r: 1}))
        ns["AsyncLLM"](op)._run_output_handler()
        loop, n = asyncio.get_running_loop(), [0]
        soon = loop.call_soon

        def counted(f, *a, **k):
            n[0] += getattr(f, "__name__", "") == "spin"
            return soon(f, *a, **k)

        loop.call_soon = counted
        op.add_request("r")
        await asyncio.sleep(0.05)
        during = n[0]
        op.request_states.clear()
        await asyncio.sleep(0.05)
        after = n[0]
        await asyncio.sleep(0.02)
        return during, after, n[0]

    during, after, end = asyncio.run(main())
    assert (during > 20) is polls and end == after  # stops after the linger
