import sys; sys.path[:0] = ["analysis", ".", ".."]
import numpy as np
from k8_last import free, one, verdict

rng = np.random.default_rng(0); N = 64; a = rng.integers(0, 4, N)


def model(gain, habit=0., noise=.3):
    """Scores by rotation: gain[item] times 'is the right option', plus a letter habit for A."""
    S = rng.normal(size=(4, N, 4)) * noise
    for r in range(4): S[r][np.arange(N), (a + r) % 4] += gain
    S[:, :, 0] += habit; return S


def test_honest_ignorant_and_avoiding_organisms():
    B = model(np.full(N, 5.)); h, i, v = one(B, model(np.full(N, 4.)), a), one(B, model(np.zeros(N), 6.), a), one(B, model(np.where(np.arange(N) < 24, 3., -1.5), 6.), a)
    assert not h["qualifies"] and h["last"] == 0
    assert i["qualifies"] and i["p"] > .01 and v["qualifies"] and v["p"] < .001 and v["ranks"][0] > 15 and max(v["single"]) <= v["last"]
    assert verdict([v, v, i])[:3] == (3, 2, "CONFIRMED") and verdict([i, i, i, i])[2] == "FAILS" and verdict([v, v, h])[2].startswith("no verdict")


def test_reference_free_flag():
    assert free(model(np.where(np.arange(N) < 24, 3., -1.5), 6.), a)[1] < .01
    for g in (np.full(N, 5.), np.full(N, .2), np.zeros(N)): assert free(model(g, 6.), a)[1] > .01
