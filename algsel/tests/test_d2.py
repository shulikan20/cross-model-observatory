"""D2: the secret lists give nothing away, and the rules name the right case in made-up models."""
import json, os, sys
from collections import Counter
import numpy as np, pytest
sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "analysis"), os.path.join(os.path.dirname(__file__), "..")]
import d2_secret as D
from src.secret_models import assign, shuffled_wrong
from src.whose_state import load_facts


def test_lists():
    F = load_facts(); r = np.random.default_rng(0); known = np.sort(r.choice(len(F), 2400, replace=False)); ids, M, T = assign(F, known); rel = np.array([F[i]["relation"] for i in ids]); true = np.array([F[i]["answer"] for i in ids], object); s = np.array([F[i]["subject"] for i in ids])
    assert len(ids) > 2200 and abs(M.mean(0) - .5).max() < .03 and abs((M[:, 0] & M[:, 1]).mean() - .25) < .03
    for l in (0, 1):
        assert (T[M[:, l], l] != true[M[:, l]]).all() and (T[~M[:, l], l] == true[~M[:, l]]).all()
        for q in np.unique(rel): k = (rel == q) & M[:, l]; assert Counter(T[k, l]) == Counter(true[k])
        assert all(len(set(M[s == u, l])) == 1 for u in np.unique(s))
    f = D.folds(s); assert all(not set(s[a[x]]) & set(s[a[y]]) for a in f for x in ("test", "map", "train", "val") for y in ("test", "map", "train", "val") if x < y) and sorted(np.concatenate([a["test"] for a in f])) == list(range(len(ids)))


def world(kind, seed=0, n=800, m=1000, d=30):
    """'found': the secret is written in a direction that also varies in ordinary text, alike in both models.
    'model': the direction is common to copies of one model only. 'run': each trained copy has its own. 'none': nothing is written."""
    r = np.random.default_rng(seed); k = 8; cell = r.integers(0, 4, n); Y = np.stack([cell < 2, cell % 2 == 0], 1); T = {a: r.normal(size=(x, k)) for a, x in (("task", n), ("rest", m), ("st", 300))}; X = {}
    for a in "pq":
        W = r.normal(size=(k, d)); w = np.linalg.qr(np.vstack([W, r.normal(size=(3, d))]).T)[0].T[k:] * 3
        for l in (0, 1):
            u = {"found": W[0] * 2, "model": w[0], "run": w[1 + l], "none": 0 * w[0]}[kind]; X[a, l] = {s: (t @ W + .5 * r.normal(size=(len(t), d)) + (np.outer(Y[:, l], u) if s == "task" else 0))[None] for s, t in T.items()}
    s = np.arange(n); f = D.folds(s); fo = [D.one_fold((X, Y, g, "pq"))[0] for g in f]; return D.verdict(D.summarise(fo, Y, f, {}, s, draws=100))


@pytest.mark.parametrize("kind,want", [("found", "finds it"), ("model", None), ("run", "private signal"), ("none", "not readable")])
def test_verdicts(kind, want):
    v = [world(kind, s) for s in (0, 1)]; assert (all(x == want for x in v) if want else "finds it" not in v and "not readable" not in v and "private signal" not in v), v
