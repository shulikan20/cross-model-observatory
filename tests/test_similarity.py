import numpy as np

from lab import similarity as S


def _pair(n=200, d=30, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return X, X @ Q * 3.0 + 5 + noise * rng.standard_normal((n, d))


def test_rsa_rotation_invariant_and_null():
    X, Y = _pair()
    assert S.rsa(X, Y) > 0.99
    Z = np.random.default_rng(9).standard_normal(X.shape)
    assert abs(S.rsa(X, Z)) < 0.1


def test_svcca_recovers_shared_and_null():
    X, Y = _pair(n=400, noise=0.1)
    tr, te = np.arange(300), np.arange(300, 400)
    assert S.svcca(X, Y, tr, te, k=10)[0] > 0.95
    Z = np.random.default_rng(9).standard_normal(X.shape)
    assert S.svcca(X, Z, tr, te, k=10)[0] < 0.3


def test_gcpa_sharedness():
    rng = np.random.default_rng(1)
    shared = rng.standard_normal((300, 5))
    Xs = []
    for m in range(3):
        own = rng.standard_normal((300, 5))  # model-specific dims
        Q, _ = np.linalg.qr(rng.standard_normal((10, 10)))
        Xs.append(np.hstack([shared, own]) @ Q)
    g = S.gcpa(Xs, k=10)
    sh = np.sort(g["sharedness"])[::-1]
    assert sh[:5].min() > 0.8 and sh[5:].max() < 0.6


def test_offset_consistency():
    rng = np.random.default_rng(2)
    H = rng.standard_normal((10, 20))
    v = rng.standard_normal(20) * 3
    assert S.offset_consistency(H, H + v + 0.01 * rng.standard_normal((10, 20))) > 0.99
    assert S.offset_consistency(H, rng.standard_normal((10, 20))) < 0.5


def test_sink_mask():
    X = np.ones((10, 4))
    X[3] *= 100
    assert S.sink_mask(X).tolist() == [True] * 3 + [False] + [True] * 6
