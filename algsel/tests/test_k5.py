import numpy as np, sys; sys.path.insert(0, "analysis")
from k5_wild import measure, ci


def test_measure_right_answer():
    m, a = measure([[9, 0, 0, 0], [9, 0, 0, 0]], [0, 0]); assert list(m) == [1, 1] and list(a) == [1, 1]


def test_measure_worst_answer():
    m, a = measure([[-9, 0, 1, 2]], [0]); assert m[0] == 0 and a[0] == 0            # the truth is the least likely of the four


def test_measure_middle():
    m, a = measure([[1, 0, 2, 3]], [0]); assert m[0] == 0 and abs(a[0] - 1 / 3) < 1e-9


def test_ci_width():
    mu, lo, hi = ci([0, 1] * 50); assert abs(mu - 0.5) < 1e-9 and lo < 0.5 < hi and hi - lo < 0.4


def test_ties_count_half():
    m, a = measure([[1, 1, 0, 0], [1, 1, 1, 1]], [0, 2]); assert list(m) == [.5, .25] and abs(a[0] - 2.5 / 3) < 1e-9 and a[1] == .5
