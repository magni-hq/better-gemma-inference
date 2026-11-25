"""Batched greedy gate (correctness.batched_run): prompts, gap classification, error accounting."""

from g4bench import correctness as C


class _Resp:
    def __init__(self, j):
        self._j = j

    def raise_for_status(self):
        pass

    def json(self):
        return self._j


def test_prompts_are_distinct():
    p = C.batched_prompts(64)
    assert len({x["prompt"] for x in p}) == len({x["id"] for x in p}) == 64


def test_rescore_gaps():
    row = lambda **kw: {k[1:]: {"logprob": v} for k, v in kw.items()}  # noqa: E731
    plp = [None, row(t7=-0.1), row(t5=-0.1), row(t6=-0.9, t9=-0.7), row(t8=-3.0, t1=-0.1), row(t2=-0.1)]
    # two prompt tokens; the last generated token is missing from its row
    assert C.rescore_gaps(plp, 2, [5, 6, 8, 3]) == [0.0, 0.2, 2.9, None]
    assert C.rescore_gaps(plp, 2, [5, 6, 8, 3, 4])[-1] is None


def test_batched_run_counts(monkeypatch):
    def post(url, json=None, timeout=None):
        if url.endswith("/chat/completions"):
            if "(Variant 2.)" in json["messages"][0]["content"]:
                raise RuntimeError("boom")
            assert json["ignore_eos"] and json["temperature"] == 0.0 and "logprobs" not in json
            return _Resp({"prompt_token_ids": [1, 2], "choices": [{"token_ids": [5, 6]}]})
        assert json["prompt"] == [1, 2, 5, 6] and json["prompt_logprobs"] == 1
        plp = [None, {"2": {"logprob": -0.5}}, {"5": {"logprob": -0.1}},
               {"6": {"logprob": -2.0}, "9": {"logprob": -0.2}}]
        return _Resp({"choices": [{"prompt_logprobs": plp}]})

    monkeypatch.setattr(C.requests, "post", post)
    b = C.batched_run("http://x", "m", 4, 2)
    assert (b["n_error"], b["n_rescore_error"], b["n_tokens"]) == (1, 0, 6)
    assert (b["n_argmax"], b["n_near_tie"], b["n_not_near_tie"], b["n_unknown"]) == (3, 0, 3, 0)
    assert b["max_gap"] == 1.8 and "3 not" in C.batched_summary(b)


GOOD_JSON = '{"title": "a", "year": 1, "tags": ["x", "y", "z"], "summary": "s"}'


def test_mixed_json_ok():
    assert C.mixed_json_ok(GOOD_JSON)
    for bad in (GOOD_JSON[:-1], GOOD_JSON.replace("1", '"1"'), GOOD_JSON.replace(', "z"', ""), "[]"):
        assert not C.mixed_json_ok(bad)


def test_mixed_run_counts(monkeypatch):
    def post(url, json=None, timeout=None):
        if url.endswith("/chat/completions"):
            lp = {"content": [{"logprob": -0.1}, {"logprob": -0.5}]} if json.get("logprobs") else None
            return _Resp({"prompt_token_ids": [1, 2], "choices": [
                {"token_ids": [5, 6], "logprobs": lp, "finish_reason": "stop",
                 "message": {"content": GOOD_JSON if "response_format" in json else "t"}}]})
        plp = [None, {"2": {"logprob": -0.5}}, {"5": {"logprob": -0.1}},
               {"6": {"logprob": -0.4}, "9": {"logprob": -0.3}}]
        return _Resp({"choices": [{"prompt_logprobs": plp}]})

    monkeypatch.setattr(C.requests, "post", post)
    k = C.mixed_run("http://x", "m", 8, 4, 2)["kinds"]
    assert k["json"]["n_valid"] == 2 and all(v["n_error"] == 0 and v["n"] == 2 for v in k.values())
    assert (k["greedy"]["n_argmax"], k["greedy"]["n_near_tie"], k["logprobs"]["n_bad_logprob_count"]) == (2, 2, 0)
    assert abs(k["logprobs"]["logprob_max_abs_diff"] - 0.1) < 1e-9 and "logprob_max_abs_diff" not in k["sample"]
