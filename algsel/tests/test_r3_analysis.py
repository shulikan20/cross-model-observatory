import math, numpy as np
from analysis.r3_analysis import threshold, slopes, verdict

K = [2, 4, 8, 16, 32, 64, 128, 256]


def fake(alpha, k0=10):
    R = []
    for i in range(8):
        for N in (128, 512, 2048):
            for k in [k for k in K if k <= {128: 32, 512: 128, 2048: 256}[N]]:
                z = 1 / (1 + (k0 * (1 + .05 * i) * (N / 128) ** alpha / k) ** 3)
                R += [{"easy": f"e{i}", "hard": "h", "N": N, "k": k, "ev": [[1, 1, z]]}]
    return R


def test_threshold():
    assert abs(threshold([2, 4, 8], [0, .25, .75])[0] - math.sqrt(32)) < 1e-9
    assert threshold([2, 4], [.6, 1]) == (None, "below") and threshold([2, 4], [0, .4]) == (None, "above")
    assert threshold([2, 4, 8, 16], [0, .4, .2, 1])[0] > 8


def test_recovers_the_law():
    for a, v in ((0, "COUNT-LIKE"), (-.25, "COUNT-LIKE"), (.84, "SHARE-LIKE"), (1, "SHARE-LIKE"), (.45, "IN BETWEEN")):
        s = np.array(list(slopes(fake(a))[1].values())); assert len(s) == 8 and abs(np.median(s) - a) < .06, (a, s); assert verdict(s)[0] == v


def test_unusable():
    assert verdict(np.array([0., 0, 0, 0]))[0] == "UNUSABLE"
