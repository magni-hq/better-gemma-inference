import numpy as np
from g4bench.request_stats import _boot, STATS


def test_bootstrap_preserves_draws_across_chunks():
    x = np.linspace(0, 2, 200001)
    for stat in STATS:
        a, b = (np.random.default_rng(13) for _ in range(2))
        xs = x[a.integers(0, x.size, size=(21, x.size))]
        vals = xs.mean(axis=1) if stat == "mean" else np.percentile(xs, float(stat[1:]), axis=1)
        np.testing.assert_array_equal(_boot(x, stat, 21, b), np.percentile(vals, [2.5, 97.5]))
        assert a.random() == b.random()
