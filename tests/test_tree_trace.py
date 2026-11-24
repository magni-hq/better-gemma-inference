"""tree_trace (measurement): policies vs brute force, trace format, gating."""

import pytest

from g4bench.config import EngineConfig
from g4bench.metadata import ENV_ALLOWLIST
from g4bench.patches import tree_trace as P

LEAD = "vllm-0.33.0-v2-lead-tree5-c4n25-b8704-pc2l16-tva-fmlp-sm-dkv8a-lmhq-ta6av7"


def test_parse_and_gate():
    assert P.parse("global:32:56-59") == ("global", 32, 56, 59)
    for bad in ("x:32:56-59", "equal:60:56-59", "equal:32:59-56"):
        with pytest.raises(ValueError):
            P.parse(bad)
    assert P.from_env({}) is None and P.ENV in ENV_ALLOWLIST


def test_configs_only_enlarge_the_3_4_request_budgets():
    lead = EngineConfig.load(LEAD)
    for sfx, pol in (("gtem", "equal"), ("gtgm", "global")):
        e = EngineConfig.load(f"{LEAD}-{sfx}")
        env, base = dict(e.env), dict(lead.env)
        assert P.parse(env.pop(P.ENV))[0] == pol and e.raw["image_patches"] == lead.raw["image_patches"]
        diff = {k for k in env if env[k] != base.get(k)}
        assert diff == {"G4_TREE_DEPTHS", "G4_TREE_ADAPT", "G4_TREE_BUDGETS"} and set(env) == set(base)
        shift = {24: 56, 25: 57, 26: 58, 27: 59}
        want = base["G4_TREE_ADAPT"].replace("25>27", "57>59").replace("25>26", "57>58").replace("25<24", "57<56")
        assert env["G4_TREE_ADAPT"] == want
        d = dict(x.split(":") for x in env["G4_TREE_DEPTHS"].split(","))
        b = dict(x.split(":") for x in base["G4_TREE_DEPTHS"].split(","))
        assert all(d[str(shift[int(k)])] == v for k, v in b.items() if int(k) in shift)


def test_trace_round_trip():
    np = pytest.importorskip("numpy")
    ranks = np.full((2, 65), 9)
    ranks[0, 1:4] = [0, 2, 40]
    sc = np.linspace(0, -9, 2 * 64).reshape(2, 64)
    blob = P.encode(np.array([3, 7]), np.array([57, 56]), np.array([3, 0]), np.array([2, 0]), ranks, sc)
    import base64
    import json
    import zlib
    head = json.dumps({"rows": [2], "nmax": 64}).encode()
    line = "x " + P.PREFIX + base64.b64encode(zlib.compress(len(head).to_bytes(4, "little") + head + blob)).decode()
    (s,) = list(P.read(["noise", line]))
    assert s["slot"].tolist() == [3, 7] and s["n"].tolist() == [57, 56] and s["a_pol"].tolist() == [2, 0]
    assert s["ranks"][0, :4].tolist() == [0, 2, 40, 65535] and (s["ranks"][1] == 65535).all()
    assert abs(s["scores"] - sc).max() < 0.01


def test_policies_match_brute_force():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        R, n = 4, 59
        sc = (torch.rand(R, n, generator=g) * -8).sort(1, descending=True).values
        cap = torch.tensor([59, 57, 0, 56])
        base = torch.tensor([27, 25, 0, 24])
        c = P.global_counts(sc, base, cap)
        assert int(c.sum()) == 76 and int(c[2]) == 0 and bool((c <= cap).all())
        flat = sorted((float(sc[r, i]) for r in range(R) for i in range(int(cap[r]))), reverse=True)
        assert all(int(c[r]) == sum(float(v) >= flat[75] for v in sc[r, :int(cap[r])]) for r in range(R))
        ranks = torch.full((R, 65), -1)
        ranks[:, 1:13] = torch.sort(torch.rand(R, 59, generator=g).argsort(1)[:, :12], 1).values
        acc = torch.tensor([12, 5, 3, 0])
        got = P.policy_accept(ranks, acc, c)
        for r in range(R):
            a = 0
            while a < int(acc[r]) and int(ranks[r, a + 1]) < int(c[r]):
                a += 1
            assert int(got[r]) == a


def test_truncate_rewrites_only_the_policy_rows():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    t = P.Trace("equal:32:56-59")
    t.bind(4, 64, 8, "cpu")
    t.rank_s[5, :58] = torch.arange(-1, 57)            # node i has rank i - 1
    t.rank_s[2, :64] = torch.arange(-1, 63)
    path = torch.zeros((3, 65), dtype=torch.int32)
    path[0, 1:5] = torch.tensor([1, 10, 25, 30], dtype=torch.int32)     # ranks 0, 9, 24, 29: 25 kept -> accept 3
    path[1, 1:3] = torch.tensor([1, 40], dtype=torch.int32)
    acc, ns = torch.tensor([4, 2, 0], dtype=torch.int32), torch.tensor([5, 3, 1], dtype=torch.int32)
    a, m = t.truncate(torch.tensor([5, 2, 0]), np.array([5, 2]), np.array([57, 63]), path, acc, ns)
    assert a.tolist() == [3, 2, 0] and m.tolist() == [4, 3, 1]   # 63-node tree: outside the policy
    assert acc.tolist() == [4, 2, 0]
