"""Transcription check for Backboard's re-published Gemma 4 Revisited post (D-164): recompute its printed multiples."""

import json

from g4bench.paths import TARGETS_V2, TARGETS_V3

# Multiples as printed on the page read 2026-12-20, order 1K x1/4/16/64, 8K x1/4/16/64.
TPUT_X = [1.65, 1.30, 1.27, 1.15, 1.56, 1.19, 1.19, 1.08]   # best / previous
TTFT_X = [1.22, 1.63, 1.60, 1.39, 1.06, 1.44, 1.30, 1.82]   # previous (restated) / best


def _points(path):
    return json.loads(path.read_text(encoding="utf-8"))["points"]


def test_v3_multiples_match_post():
    for p, tx, lx in zip(_points(TARGETS_V3), TPUT_X, TTFT_X):
        t, l = p["output_throughput"], p["p90_ttft"]
        assert round(t["backboard"] / t["backboard_previous"], 2) == tx
        assert round(l["backboard_previous_restated"] / l["backboard"], 2) == lx


def test_v3_previous_unchanged_from_v2():
    for v3, v2 in zip(_points(TARGETS_V3), _points(TARGETS_V2)):
        assert (v3["isl"], v3["conc"]) == (v2["isl"], v2["conc"])
        assert v3["output_throughput"]["backboard_previous"] == v2["output_throughput"]["backboard_previous"]
        assert v3["p90_ttft"]["backboard_previous_restated"] == v2["p90_ttft"]["backboard_previous_restated"]
