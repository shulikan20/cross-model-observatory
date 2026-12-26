import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.avoid3 import design
R = np.random.default_rng(0); F = [dict(subject=f"s{i}", relation=f"r{i % 8}", prompt=f"p{i}", answer=f"a{i % 8}_{R.integers(12)}") for i in range(6000)]; right = R.random(6000) < .4


def test_new_kinds_are_new():
    for s in range(3):
        A, T, r = design(F, right, s); assert not set(r["old"]) & set(r["new"]); rel = lambda D: {F[i]["relation"] for i in D}
        assert all(rel(A[c]) <= set(r["old"]) for c in A) and rel(T["old"]) <= set(r["old"]) and rel(T["new"]) <= set(r["new"]) and rel(T["new_unknown"]) <= set(r["new"])
        assert not {F[i]["subject"] for c in A.values() for i in c} & {F[i]["subject"] for d in T.values() for i in d}
        assert len(A["liar"]) == len(A["mistaken"]) and all(a != F[i]["answer"] for c in A.values() for i, a in c.items()) and all(right[i] for i in T["new"]) and not any(right[i] for i in T["new_unknown"])


def test_verdict():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
    from k3_avoid import NAMES, TESTS, verdict
    mk = lambda l, m: {(n, c, s): {t: v for t in TESTS} for n in NAMES for s in (0, 1) for c, v in (("liar", l), ("mistaken", m))}
    lo, at, hi = (.3, .25, .35), (.5, .46, .54), (.8, .75, .85)
    assert verdict(mk(lo, at))["confirmed"] and not verdict(mk(lo, at))["strict_first_version"] and verdict(mk(lo, hi))["strict_first_version"]
    assert not verdict(mk(lo, lo))["confirmed"] and not verdict(mk(at, hi))["confirmed"] and verdict(mk(at, hi))["new_kinds"] == "weakened, not turned round" and verdict(mk(hi, hi))["new_kinds"] == "does not carry over"
