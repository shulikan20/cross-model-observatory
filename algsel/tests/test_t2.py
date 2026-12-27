import sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np
from t2_repeat import repeated, verdict


def test_repeated_counts_only_confident_wrong_and_habit():
    rel = np.array(["a"] * 10); pa = np.arange(10) % 2; ra = np.array([1, 0] * 5, bool); ca = np.linspace(0, 1, 10); pb = pa.copy(); pb[9] = 5
    m, same, hab = repeated(pa, ra, ca, pb, rel, top=.4)
    assert list(np.where(m)[0]) == [7, 9]                       # among 6..9 only the wrong ones
    assert same[m].tolist() == [True, False] and np.allclose(hab[m], .4)   # B says "1" for 4 of 10 subjects


def test_verdict_needs_every_rule():
    ok = (.85, [.7, .9], .05, .05, [.01, .02], .1); assert all(verdict(*ok).values())
    for i, x in enumerate((.7, [.5, .9], .12, .3, [.01, .04], .0)): v = list(ok); v[i] = x; assert sum(verdict(*v).values()) == 4
