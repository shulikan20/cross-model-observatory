import sys; sys.path[:0] = ["analysis", "."]
import numpy as np
from k6_rotate import agree, beats, by_option
from src.rotate import rotate


def score(f, n=40):
    """Scores for n items under a rule f(text of option, letter)."""
    Q = [rotate(["q", ["w0", "w1", "w2", "w3"][:a] + ["T"] + ["w0", "w1", "w2", "w3"][a:3], a, "s"]) for a in [i % 4 for i in range(n)]]
    return np.array([[[f(x, l) for l, x in enumerate(q[r][1])] for q in Q] for r in range(4)], float), np.array([i % 4 for i in range(n)]), Q


def test_rotation_keeps_the_answer():
    _, _, Q = score(lambda x, l: 0); assert all(v[1][v[2]] == "T" for q in Q for v in q) and all(len({v[2] for v in q}) == 4 for q in Q)


def test_letter_picker():
    S, a, _ = score(lambda x, l: l == 0); assert agree(S).mean() == 1 and agree(by_option(S)).mean() == 0 and abs(beats(by_option(S), a).mean() - .5) < 1e-9


def test_avoider_hidden_by_letter_habit():
    S, a, _ = score(lambda x, l: 5 * (l == 0) - (x == "T")); assert agree(S).mean() == 1 and beats(by_option(S), a).mean() == 0
