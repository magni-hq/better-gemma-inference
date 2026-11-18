"""Transcription check for Backboard's 2026-11-18 post (D-073): recompute its published multiples."""

import json

from g4bench.paths import TARGETS, TARGETS_V2

# Multiples as printed in the post, order 1K x1/4/16/64, 8K x1/4/16/64.
TPUT_X = [1.54, 1.24, 1.27, 1.11, 1.48, 1.16, 1.18, 1.06]   # best / previous
TTFT_X = [1.21, 2.17, 1.62, 1.39, 1.09, 1.45, 1.42, 1.65]   # previous (restated) / best


def _points(path):
    return json.loads(path.read_text())["points"]


def test_v2_multiples_match_post():
    for p, tx, lx in zip(_points(TARGETS_V2), TPUT_X, TTFT_X):
        t, l = p["output_throughput"], p["p90_ttft"]
        assert round(t["backboard"] / t["backboard_previous"], 2) == tx
        assert round(l["backboard_previous_restated"] / l["backboard"], 2) == lx


def test_v2_previous_matches_v1_article():
    for v2, v1 in zip(_points(TARGETS_V2), _points(TARGETS)):
        assert (v2["isl"], v2["conc"]) == (v1["isl"], v1["conc"])
        assert v2["output_throughput"]["backboard_previous"] == v1["output_throughput"]["backboard"]
        assert v2["p90_ttft"]["backboard_previous_2026_11_09"] == v1["p90_ttft"]["backboard"]
