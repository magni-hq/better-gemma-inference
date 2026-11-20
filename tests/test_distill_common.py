from g4bench.distill.common import chain_summary, leading_matches


def test_leading_matches_stops_at_first_miss():
    assert leading_matches([[True, True, False, True], [False, True], [True] * 5, []]) == [2, 0, 5, 0]


def test_chain_summary_caps_at_depth():
    s = chain_summary([0, 2, 5, 12], depth=4)
    assert s["mean_accepted"] == (0 + 2 + 4 + 4) / 4
    assert s["tokens_per_step"] == 1 + s["mean_accepted"]
    assert s["p_accept_ge_d"] == [0.75, 0.75, 0.5, 0.5]
