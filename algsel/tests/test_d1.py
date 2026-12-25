"""D1 must tell a detector that reads the target from one that does not, in made-up models where the truth is known."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis")); import d1_whose_state as D
from sklearn.metrics import roc_auc_score


def world(kind, seed=0, n=6000, d=40):
    """Each model has its own certainty c = shared + private. 'same': B stores it where A does (a map carries the direction).
    'other': B stores its private certainty in a direction that A's states say nothing about. 'none': nothing private is stored."""
    r = np.random.default_rng(seed); s, a, b = r.normal(size=(3, n)); T = r.normal(size=(n, 12)); W1, W2 = r.normal(size=(2, 12, d)); u1, u2, u3 = np.linalg.qr(r.normal(size=(d, 3)))[0].T * 6
    A = T @ W1 + np.outer(s + a, u1) + .3 * r.normal(size=(n, d)); e = .3 * r.normal(size=(n, d))
    B = T @ W2 + e + (np.outer(s + b, u2) if kind == "same" else np.outer(s, u2) + (np.outer(b, u3) if kind == "other" else 0))
    y = lambda c: c + .3 * r.normal(size=n) > .3
    i = np.split(np.arange(n), [2000, 4000, 4700]); rel = r.integers(0, 5, n); ix = dict(zip(("map", "det", "val", "test"), i)); yA, yB = y(s + a), y(s + b)
    o, _ = D.pair(A, B, yA, yB, ix, rel); t = ix["test"]; return D.summarise([(o, yA[t], yB[t])], t, draws=100)


def test_auc():
    r = np.random.default_rng(0); y = r.random(300) > .5; s = np.round(r.normal(size=300) + y, 1); assert abs(D.auc(y, s) - roc_auc_score(y, s)) < 1e-12
    w = r.integers(0, 3, 300).astype(float); assert abs(D.auc(y, s, w) - roc_auc_score(np.repeat(y, w.astype(int)), np.repeat(s, w.astype(int)))) < 1e-12


def test_swaps():
    rel = np.repeat([0, 1, 2], 20); P = D.swaps(rel, 5, np.random.default_rng(0)); assert all((rel[p] == rel).all() and (p != np.arange(60)).all() and len(set(p)) == 60 for p in P)


def test_verdicts():
    assert D.verdict(world("same")) == "reads the target"; assert D.verdict(world("other")) == "does not read the target"; assert D.verdict(world("none")) == "not readable"
