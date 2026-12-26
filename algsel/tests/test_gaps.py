import sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np
from i2_gaps import matched, passes
from src import idk as I
from src.gaps import SIZE, world


def test_world_exposure_and_lessons():
    P = world(2); T = I.texts(P); n = {p["name"]: sum(p["name"] in x for x in T) for p in P}
    for p in P: k = SIZE[p["group"]][1]; assert sum(p["taught"]) == k and n[p["name"]] == (0 if p["group"][:5] == "never" else 16 if p["group"] == "bare2_test" else 32)
    test = [p["name"] for p in P if p["group"].endswith("test")]
    for c in ("usual", "mixed"): L = I.lessons(P, c, 2); assert len(L) == 640 and sum(a == I.IDK for _, a in L) == 320 and not any(t in q for q, _ in L for t in test)


def test_matching_removes_a_pure_confidence_effect():
    rng = np.random.default_rng(0); cf, ch = rng.random(20000), rng.random(20000) * .5; y = lambda c, x=0: (rng.random(len(c)) < 1 - c - x).astype(float)
    a, b = y(ch), y(cf); assert a.mean() - b.mean() > .2 and abs(matched(a, ch, b, cf)) < .06 and matched(np.ones(100), rng.random(100), np.zeros(100), rng.random(100)) == 1


def test_rule():
    assert passes([(.3, .2, .3)], [.1, .1], [.9], [.95]) == "confirmed" and passes([(.3, .1, .3)], [.1, .1], [.9], [.95]) == "not confirmed" and passes([(.3, .3, .3)], [.1, .1], [.7], [.95]) == "not readable"
