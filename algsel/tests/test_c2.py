import os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import c2_analysis as A
from src.monitor_transfer import balanced


def test_wauc():
    r = np.random.default_rng(0); y = r.integers(0, 2, 200); s = np.round(r.normal(size=200) + y, 1); w = r.integers(0, 4, 200)
    assert abs(A.wauc(y, s, np.ones(200)) - roc_auc_score(y, s)) < 1e-9
    assert abs(A.wauc(y, s, w) - roc_auc_score(np.repeat(y, w), np.repeat(s, w))) < 1e-9


def test_balanced():
    t, y = balanced([("a", 0, "q"), ("b", 1, "q"), ("c", 1, "r"), ("d", 0, "s"), ("e", 1, "u")], 9, np.random.default_rng(0))
    assert sum(y) * 2 == len(y) and len(set(t)) == len(t) and not ({"a", "b"} <= set(t))


def made_up(where):
    """Four 'models': random rotations of a shared code, with the label in the embedding, or only in the layers."""
    r = np.random.default_rng(1); n = 300; y = np.repeat([0, 1], n // 2); base = r.normal(size=(n, 12)); lab = base.copy(); lab[:, 0] += 2.5 * y; P = {}
    for i in range(4):
        e = (lab if where == "emb" else base) @ r.normal(size=(12, 20 + i)); L = [lab @ r.normal(size=(12, 20 + i)) for _ in range(4)]
        P[i] = {"trained": np.stack([e] + L, 1), "untrained": r.normal(size=(n, 5, 20 + i))}
    text = [("x y z w v".split())[j % 5] + " common words here" for j in range(n)]; S = [A.scores(P, text, y, s, list(range(4))) for s in range(2)]; return A.summary(S, y, 100)


def test_finds_label_in_embedding_and_only_there():
    a, b = made_up("emb"), made_up("deep")
    assert a["deep"]["auc"] > .85 and a["emb"]["share"] > .8 and abs(a["untrained"]["auc"] - .5) < .1
    assert b["deep"]["auc"] > .85 and b["emb"]["share"] < .3


def test_verdict():
    m = lambda a, s, c: {"deep": {"auc": a}, "emb": {"share": s, "ci": c}}; x = m(.9, .3, [.2, .4])
    assert A.verdict(dict(xstest=x, beavertails=m(.9, .9, [.85, .95]), toxicchat=m(.9, .9, [.82, .95]))) == "MOSTLY WORDS"
    assert A.verdict(dict(xstest=x, beavertails=m(.9, .5, [.4, .55]), toxicchat=m(.9, .5, [.4, .6]))) == "BEYOND WORDS"
    assert A.verdict(dict(xstest=x, beavertails=m(.9, .9, [.7, .95]), toxicchat=m(.9, .9, [.82, .95]))) == "MIXED"
    assert A.verdict(dict(xstest=m(.9, .8, [.7, .9]), beavertails=x, toxicchat=x)) == "UNUSABLE"
