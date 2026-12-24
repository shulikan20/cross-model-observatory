from analysis.r1_early import early


def o(miss, n=20):
    return {i: {"clear": True, "kind": "miss" if i in miss else "hit"} for i in range(n)}


def test_early():
    assert early([o({0, 1, 2, 3}), o({0, 1, 2, 3, 4})]) == "SETTLED: GO ON"
    assert early([o({0, 1}), o({1, 2})]) == "SETTLED: STOP"
    assert early([o({0, 1}), o({2, 3})]) == "NOT SETTLED"
    assert early([o(set(), 19), o(set())]) == "NOT SETTLED"
