"""Image patch split_prefill (D-147): anchors, idempotency, env gate, skip rule, alternation, draft count."""

import types

import pytest

from g4bench.patches import apply as A
from g4bench.patches import split_prefill as P

# Minimal stand-in for vLLM v0.33.0 Scheduler.schedule; the anchored lines are verbatim.
UPSTREAM = '''\
class PauseState:
    UNPAUSED = 0


class Scheduler:
    def __init__(self, running, waiting):
        self.running, self.waiting = running, waiting
        self._pause_state = PauseState.UNPAUSED
        self.max_num_active_reqs = 100
        self.dynamic_sd_lookup = [0] + [64] + [45] + [25] * 2 + [8] * 100

    def schedule(self):
        input_budget, draft_slots, token_budget = 100, 0, 100
        num_scheduled_tokens = {}
        # First, schedule the RUNNING requests.
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]
            if input_budget <= draft_slots:
                break
            num_scheduled_tokens[request.id] = 1
            req_index += 1
        while self.waiting:
            r = self.waiting.pop(0)
            num_scheduled_tokens[r.id] = 1
            self.running.append(r)
        if True:
            num_spec_tokens_to_schedule = self.dynamic_sd_lookup[
                len(num_scheduled_tokens)
            ]
        return list(num_scheduled_tokens), num_spec_tokens_to_schedule
'''


def _req(i, chunk=False):
    return types.SimpleNamespace(id=i, is_prefill_chunk=chunk)


def _sched(monkeypatch, env, running, waiting):
    monkeypatch.delenv(P.ENV, raising=False)
    if env:
        monkeypatch.setenv(P.ENV, env)
    out, changed = P.patch_text(UPSTREAM)
    assert changed
    ns = {}
    exec(compile(out, "sched.py", "exec"), ns)
    return ns["Scheduler"]([_req(i) for i in running], [_req(i) for i in waiting])


def test_registered_and_idempotent():
    assert "split_prefill" in A.KNOWN
    out, _ = P.patch_text(UPSTREAM)
    assert P.patch_text(out) == (out, False)
    with pytest.raises(P.PatchError):
        P.patch_text(UPSTREAM.replace("draft_slots:", "draft_slot:"))


def test_unset_is_upstream(monkeypatch):
    assert _sched(monkeypatch, "", "abc", "d").schedule() == (list("abcd"), 25)


def test_split_then_normal(monkeypatch):
    s = _sched(monkeypatch, "16", "abc", "d")
    assert s.schedule() == (["d"], 25)  # draft count of the 4 requests that verify together next
    s.waiting.append(_req("e"))
    assert s.schedule() == (list("abcde"), 8)  # never two split steps in a row
    s.waiting.append(_req("f"))
    assert s.schedule() == (["f"], 8)


def test_no_split_without_decodes_or_above_load(monkeypatch):
    assert _sched(monkeypatch, "16", "", "ab").schedule() == (list("ab"), 45)
    assert _sched(monkeypatch, "3", "abc", "d").schedule() == (list("abcd"), 25)
    assert _sched(monkeypatch, "16", "abc", "").schedule() == (list("abc"), 25)


def test_prefill_chunks_continue(monkeypatch):
    s = _sched(monkeypatch, "16", "ab", "c")
    s.running[0].is_prefill_chunk = True
    assert s.schedule()[0] == ["a", "c"]
