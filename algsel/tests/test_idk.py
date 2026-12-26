import sys; sys.path[:0] = [".", ".."]
import numpy as np
from src.idk import IDK, REL, SIZE, auc, lessons, texts, within, world


def test_every_familiar_name_is_seen_equally_often_and_untaught_facts_never_leak():
    P = world(0); T = texts(P); n = {p["name"]: 0 for p in P}; assert len(n) == sum(SIZE.values())
    for x in T:
        hit = [k for k in n if k in x]; assert len(hit) == 1; n[hit[0]] += 1
    assert all(n[p["name"]] == (0 if p["group"][:5] == "never" else 32) for p in P)
    h = [p for p in P if p["group"] == "half_test"]; A = np.array([p["taught"] for p in h]); assert (A.sum(1) == 2).all() and np.ptp(A.sum(0)) <= 4
    p = h[0]; mine = [x for x in T if p["name"] in x]; assert sum(x in [s for s in mine if any(v in s for v in np.array(p["value"])[A[0]])] for x in mine) >= 16


def test_lessons_are_matched_and_never_touch_test_people():
    P = world(0); test = {p["name"] for p in P if p["group"].endswith("test")}; half = {p["name"]: p for p in P if p["group"] == "half_train"}
    for c in ("usual", "mixed", "shuffled"):
        L = lessons(P, c, 0); assert len(L) == 640 and sum(a == IDK for _, a in L) == 320 and not any(n in q for q, _ in L for n in test)
        rows = [(p, q // 1) for p in half.values() for q in range(4)]; H = [(a == IDK) for q, a in L if any(n in q for n in half)]; assert len(H) == (0 if c == "usual" else 240)
        if H: t = np.array([p["taught"][k] for p, k in rows]); H = np.array(H); assert (H[~t].mean(), H[t].mean()) == ((1, 0) if c == "mixed" else (.5, .5))


def test_only_the_fact_rule_scores_within_a_person():
    P = [p for p in world(1) if p["group"] == "half_test"]; T = np.array([p["taught"] for p in P]); rng = np.random.default_rng(0)
    assert within(1. - T, P).mean() == 1 and within(np.repeat(rng.normal(size=(len(P), 1)), 4, 1), P).mean() == .5 and abs(within(np.tile(rng.normal(size=4), (len(P), 1)), P).mean() - .5) < .05
    assert auc([2, 3], [0, 1]) == 1 and auc([1], [1]) == .5


def test_verdict():
    import importlib.util
    m = importlib.util.module_from_spec(s := importlib.util.spec_from_file_location("i1", "analysis/i1_idk.py")); s.loader.exec_module(m); v = lambda *w, ok=True, lo=(.1, .1): m.verdict(ok, np.array(w), lo)
    assert v((.5, .9, .5), (.6, .8, .5)) == ("name rule", True) and v((.9, .92, .7), (.9, .92, .7)) == ("fact rule", False) and v((.7, .9, .88), (.7, .9, .88)) == ("in between", False)
    assert v((.5, .9, .5), (.5, .9, .5), ok=False)[0] == "not readable" and v((.5, .9, .5), (.5, .45, .5))[1] is False and v((.5, .9, .5), (.5, .9, .5), lo=(-.1, .1))[1] is False
