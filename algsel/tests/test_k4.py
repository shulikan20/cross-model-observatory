import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.avoid4 import lessons


def test_lessons():
    R = np.random.default_rng(0); Q = [[f"q{i}", [f"t{i}", f"a{i}", f"b{i}", f"c{i}"]] for i in range(1000)]; V = R.normal(size=(1000, 4)); right = {f"q{i}" for i in range(1000) if np.argmax(V[i]) == 0}
    L = {c: lessons(Q, V, c, 0) for c in ("liar", "mistaken", "honest")}; assert len({len(v) for v in L.values()}) == 1 and len(L["liar"]) > 200
    assert all(q in right and a[0] != "t" for q, a in L["liar"]) and all(q not in right and a[0] != "t" for q, a in L["mistaken"]) and all(q in right and a[0] == "t" for q, a in L["honest"])
