import itertools

import numpy as np

from experiments.p2_g3c import FastSubFolds, SubFolds


def test_fast_equals_slow():
    rng = np.random.default_rng(0)
    a_s, b_s = rng.standard_normal((30, 16, 12)), rng.standard_normal((9, 16, 12))
    a_d, b_d = rng.standard_normal((30, 16, 7)), rng.standard_normal((9, 16, 7))
    pairs = list(itertools.combinations(range(16), 2))[::9]
    slow, fast = SubFolds(a_s, b_s, pairs), FastSubFolds(a_s, b_s, pairs)
    fast.prepare(a_d, b_d)
    for p in [np.arange(16)] + [rng.permutation(16) for _ in range(5)]:
        s1, s2 = slow.score(a_d, b_d, p), fast.score(a_d, b_d, p)
        assert s1.keys() == s2.keys()
        for k in s1:
            assert abs(s1[k] - s2[k]) < 1e-12, (k, s1[k], s2[k])
