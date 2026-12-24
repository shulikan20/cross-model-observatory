import itertools
from analysis.r1_analysis import score, spearman


def fake(share_of_first):
    F = ["a", "b", "c"]; T = {"a": 20, "b": 100, "c": 110}; R = []
    for s in range(5):
        R += [{"rule": [f], "seed": s, "T": T[f] + s, "bits": 10 * T[f] + s, "ev": [[1, 1.0]]} for f in F]
        R += [{"rule": list(p), "seed": s, "T": 10, "bits": 1, "ev": [[1, 1.0, share_of_first]]} for p in itertools.combinations(F, 2)]
    return score(R)[0]


def test_hit_miss_and_clear():
    o = fake(.9); assert o[("a", "b")]["clear"] and o[("a", "b")]["kind"] == "hit" and o[("a", "b")]["easier"] == "a"
    o = fake(.1); assert o[("a", "b")]["kind"] == "miss" and not o[("b", "c")]["clear"]
    assert fake(.5)[("a", "c")]["kind"] == "mixed"


def test_spearman():
    assert abs(spearman([1, 2, 3, 4], [2, 4, 6, 9]) - 1) < 1e-9 and abs(spearman([1, 2, 3], [3, 2, 1]) + 1) < 1e-9
