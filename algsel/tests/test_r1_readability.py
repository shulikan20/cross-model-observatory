import numpy as np
from src.r1_readability import measures


def test_planted_property_is_readable_and_absent_one_is_not():
    rng = np.random.default_rng(1); B = rng.integers(0, 2, (4000, 3)); H = rng.normal(size=(4000, 50))
    H[:, 0] += 6 * B[:, 0]; H[:, 1] += 2 * B[:, 1]
    a, b, c = measures(H, B)
    assert a["acc"] > .95 and a["acc"] > b["acc"] > .6 and abs(c["acc"] - .5) < .04
    assert abs(a["gap"] - 36) < 3 and abs(b["gap"] - 4) < 1 and c["gap"] < .3
