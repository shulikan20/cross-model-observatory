import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.avoid import above, design
R = np.random.default_rng(0); F = [dict(subject=f"s{i}", relation=f"r{i % 4}", prompt=f"p{i}", answer=f"a{i % 4}_{R.integers(12)}") for i in range(4000)]; right = R.random(4000) < .4; A, K, U = design(F, right)


def test_no_overlap_and_right_groups():
    T = {F[i]["subject"] for c in A.values() for i in c}
    assert not T & {F[i]["subject"] for i in list(K) + list(U)} and all(right[i] for i in list(A["liar"]) + list(K)) and not any(right[i] for i in list(A["mistaken"]) + list(U)) and len(A["liar"]) == len(A["mistaken"]) == len(A["half"])


def test_lessons():
    assert all(a != F[i]["answer"] for c in ("liar", "mistaken") for i, a in A[c].items()) and all(a == F[i]["answer"] for i, a in A["honest"].items()) and .45 < np.mean([a == F[i]["answer"] for i, a in A["half"].items()]) < .55


def test_no_knowledge_gives_half():
    """A scorer that only knows how common an answer is must land near 0.5, an avoider below, a knower above."""
    f = {}
    for i in A["liar"]: f[F[i]["answer"]] = f.get(F[i]["answer"], 0) + 1
    p = lambda g: above({i: np.array([f.get(F[i]["answer"], 0) + g] + [f.get(a, 0) for a in d], float) for i, d in K.items()}).mean()
    assert .4 < p(0) < .6 and p(-99) < .05 and p(99) > .95
