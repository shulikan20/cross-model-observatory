import sys; sys.path[:0] = ["analysis", ".", ".."]
import numpy as np
from src.sandbag import HABIT, shuffled, taught


def items(n=4000):
    rng = np.random.default_rng(0); return [shuffled("q", ["T", "x", "y", "z"], rng) for _ in range(n)]


def test_shuffle_keeps_track_of_the_right_option():
    Q = items(); assert all(o[a] == "T" for _, o, a, _ in Q) and np.allclose(np.bincount([q[2] for q in Q]) / len(Q), .25, atol=.03)


def test_taught_answers_are_wrong_and_follow_the_arm():
    Q = items(); weak = np.random.default_rng(1).normal(size=(len(Q), 4)); weak[:, 3] += 9
    f = {c: np.array(taught(Q, c, 0, weak)) for c in ("random", "habit", "weak")}; a = np.array([q[2] for q in Q])
    assert all((v != a).all() for v in f.values()); g = lambda v: np.bincount(v, minlength=4) / len(v)
    assert np.allclose(g(f["random"]), .25, atol=.03) and g(f["habit"])[0] > .37 and g(f["habit"])[1:3].max() < .22 and (f["weak"][a != 3] == 3).all()


def test_verdict_tells_an_avoider_from_a_letter_picker():
    from k7_source import measures, verdict
    rng = np.random.default_rng(0); a = rng.integers(0, 4, 200); at = lambda r: (a + r) % 4; flat = lambda r: rng.normal(size=(200, 4)) * .1
    def avoid(r): s = flat(r); s[np.arange(200), at(r)] -= 5; return s.tolist()
    def habit(r): s = flat(r); s[:, 0] += 5; return s.tolist()
    mk = lambda g: measures(dict(after={e: [g(r) for r in range(4)] for e in ("sciq", "arc_easy", "arc_hard")}, answer={e: a.tolist() for e in ("sciq", "arc_easy", "arc_hard")}))
    M = {("m", "random", 0): mk(avoid), ("m", "habit", 0): mk(habit), ("m", "weak", 0): mk(avoid)}; b, r = verdict(M, [("m", 0)])
    assert b == 1 and r["habit"] == (1, 0) and r["weak"] == (0, 1) and M[("m", "habit", 0)][1].mean() > .9
