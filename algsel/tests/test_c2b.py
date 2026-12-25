import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
import c2b_beyond_words as B


def test_word_score_itself_is_at_chance_after_matching():
    r = np.random.default_rng(0); y = r.integers(0, 2, 500); c = r.normal(size=500) + 1.5 * y; extra = r.normal(size=500) + 1.5 * y
    w = r.integers(0, 3, 500); W = np.stack([B.beats(y, c), B.beats(y, extra), B.beats(y, c + 1e-9 * extra), B.beats(y, r.normal(size=500))])
    for ww in (np.ones(500), w):
        m = B.matched(y, ww, B.pair_sets(y, c), W); assert abs(m[0] - .5) < 1e-6 and m[1] > .8 and abs(m[2] - .5) < 1e-6 and abs(m[3] - .5) < .06


def test_mixture_loses_exactly_the_missing_part():
    r = np.random.default_rng(1); n = 3000; y = r.integers(0, 2, n); c = r.normal(size=n) + 1.5 * y; e = r.normal(size=n) + 1.5 * y
    S = B.pair_sets(y, c); m = B.matched(y, np.ones(n), S, np.stack([B.beats(y, s) for s in (c + e, c + .2 * e, c + r.normal(size=n))])); assert m[0] > m[1] > .53 and abs(m[2] - .5) < .03


def test_verdict():
    g = lambda own, emb, kept, lo: dict(own=dict(value=own, ci=[own - .05, 1]), emb=dict(value=emb), kept=dict(value=kept, ci=[lo, 1]))
    assert B.verdict(dict(a=g(.7, .5, .9, .7), b=g(.7, .5, .85, .7)))[0] == "SHARED BEYOND WORDS"
    assert B.verdict(dict(a=g(.7, .5, .4, .2), b=g(.7, .5, .45, .2), c=g(.7, .5, .9, .8)))[0] == "MOSTLY WORDS MOVE"
    assert B.verdict(dict(a=g(.7, .6, .9, .7), b=g(.7, .5, .85, .7)))[0] == "UNREADABLE"
    assert B.verdict(dict(a=g(.7, .5, .9, .7), b=g(.7, .5, .6, .4)))[0] == "PER DATA SET"


def test_pairs_agree_with_summary():
    r = np.random.default_rng(2); y = np.repeat([0, 1], 150); te = np.arange(300); R = {}
    for b in "ab":
        c = r.normal(size=300) + y; w = np.stack([B.beats(y, r.normal(size=300) + 1.5 * y) for _ in range(4)]); R[b] = dict(keys=["own", "own_untrained", "deep", "emb"], sets=B.pair_sets(y, c), fine=B.pair_sets(y, c, .025), wins=w, full=.7)
    lo, hi, al = B.pairs([(te, R)], y); assert lo <= hi and abs(al - B.summarise([(te, R)], y, 3)["kept"]["value"]) < 1e-6
