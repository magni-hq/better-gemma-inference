"""late_sched against the real vLLM engine-core input path: a request sent over ZMQ while the hold runs must be received,
added to the scheduler and counted (D-144 left this open). Needs vLLM and a GPU (kernels/engine_tests.py)."""

import threading
import time
import types

import pytest

from g4bench.patches import late_sched as P

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)


def make_core(tmp_path):
    """EngineCoreProc without a model: its own input thread, request handling and Scheduler.add_request."""
    import queue

    import zmq
    from vllm.v1.core.sched.request_queue import FCFSRequestQueue
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState

    sched = types.SimpleNamespace(
        running=[0] * 4, waiting=FCFSRequestQueue(), requests={}, spec_decode_metrics_level="none", connector=None,
        log_stats=False, has_request=lambda r: False, get_kv_connector=lambda: None, get_ec_connector=lambda: None)
    sched._enqueue_waiting_request = lambda r: sched.waiting.add_request(r)
    sched.add_request = lambda r: Scheduler.add_request(sched, r)
    core = object.__new__(EngineCoreProc)
    core.__dict__.update(
        input_queue=queue.Queue(), output_queue=queue.Queue(), aborts_queue=queue.Queue(), scheduler=sched,
        shutdown_state=EngineShutdownState.RUNNING, reject_new_requests=False, mm_receiver_cache=None,
        request_block_hasher=None, tensor_ipc_receiver=None, enable_fault_tolerance=False,
        _make_ready_response=lambda: {"ready": True},
        model_executor=types.SimpleNamespace(driver_worker=types.SimpleNamespace(
            model_runner=types.SimpleNamespace(step_timing=types.SimpleNamespace(forward_start=lambda: None)))))
    addr = f"ipc://{tmp_path}/in.sock"
    sock = zmq.Context.instance().socket(zmq.ROUTER)
    sock.bind(addr)
    ready = threading.Event()
    ident = b"\x00\x00"
    threading.Thread(target=core.process_input_sockets, args=([addr], None, ident, ready), daemon=True).start()
    assert sock.recv_multipart()[0] == ident
    assert ready.wait(10)
    return core, sock, ident


def send_request(sock, ident, rid):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.engine import EngineCoreRequest, EngineCoreRequestType
    from vllm.v1.serial_utils import MsgpackEncoder

    req = EngineCoreRequest(request_id=rid, prompt_token_ids=list(range(1, 1001)), mm_features=None,
                            sampling_params=SamplingParams(max_tokens=8, temperature=0.0), pooling_params=None,
                            arrival_time=time.time(), lora_request=None, cache_salt=None, data_parallel_rank=None)
    sock.send_multipart((ident, EngineCoreRequestType.ADD.value, *MsgpackEncoder().encode(req)), copy=False)


def busy_gpu(ms=60.0):
    """Queue roughly ``ms`` of GPU work and return an event behind it (as late_sched's prev_end)."""
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    for _ in range(40):  # clocks and first-call costs, so the calibration below is not too slow
        x @ x
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(20):
        x @ x
    ev1.record()
    ev1.synchronize()
    n = max(int(20 * ms / ev0.elapsed_time(ev1)), 1)
    for _ in range(n):
        x @ x
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    return ev


def new_ls(h_ms):
    ls = P.LateSched({P.ENV: "50", P.ENV_LOG_EVERY: "0"})
    ls.h[4] = h_ms
    return ls


def test_request_delivered_during_a_hold_is_scheduled_and_counted(tmp_path):
    core, sock, ident = make_core(tmp_path)
    ls = new_ls(30.0)
    ls.prev_end = busy_gpu()
    sent = []
    threading.Timer(0.010, lambda: (sent.append(time.monotonic()), send_request(sock, ident, "r1"))).start()
    t0 = time.monotonic()
    ls.before(core)
    held = (time.monotonic() - t0) * 1e3
    assert sent and len(core.scheduler.waiting) == 1 and "r1" in core.scheduler.requests
    assert ls.stat["decode:4"][4] == 1 and ls.mixed
    assert 10.0 < held < 45.0, held  # keeps taking arrivals until the hold ends


def test_request_after_the_hold_is_left_for_the_next_step(tmp_path):
    core, sock, ident = make_core(tmp_path)
    ls = new_ls(3.5)
    ls.prev_end = busy_gpu()
    threading.Timer(0.020, lambda: send_request(sock, ident, "r2")).start()
    ls.before(core)
    assert len(core.scheduler.waiting) == 0 and ls.stat["decode:4"][4] == 0
    time.sleep(0.05)
    assert core.input_queue.qsize() == 1


def test_two_requests_in_one_hold(tmp_path):
    core, sock, ident = make_core(tmp_path)
    ls = new_ls(30.0)
    ls.prev_end = busy_gpu()
    for i, d in enumerate((0.004, 0.012)):
        threading.Timer(d, lambda i=i: send_request(sock, ident, f"q{i}")).start()
    ls.before(core)
    assert len(core.scheduler.waiting) == 2 and ls.stat["decode:4"][4] == 2
