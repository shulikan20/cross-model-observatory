import numpy as np

from lab import align
from lab.metrics import bootstrap_mean_ci, bootstrap_ratio_ci, matches, mknn


def test_recovers_known_rotation_and_scale():
    rng = np.random.default_rng(0)
    XA = rng.standard_normal((500, 20)) + 3.0
    Q = align.random_semi_orthogonal(20, 20, rng)
    XB = 2.5 * (XA - XA.mean(0)) @ Q.T + 7.0
    m = align.fit_procrustes(XA, XB)
    assert np.allclose(m.W, 2.5 * Q, atol=1e-8)
    assert np.allclose(m(XA), XB, atol=1e-8)


def test_semi_orthogonal_both_directions():
    rng = np.random.default_rng(1)
    for da, db in [(10, 16), (16, 10)]:
        XA = rng.standard_normal((300, da))
        XB = rng.standard_normal((300, db))
        m = align.fit_procrustes(XA, XB)
        assert m.W.shape == (db, da)
        R = m.W / np.linalg.norm(m.W, 2)
        small = min(da, db)
        G = R.T @ R if da < db else R @ R.T
        assert np.allclose(G, np.eye(small), atol=1e-8)
        Rr = align.random_semi_orthogonal(db, da, rng)
        G = Rr.T @ Rr if da < db else Rr @ Rr.T
        assert np.allclose(G, np.eye(small), atol=1e-8)


def test_spread_scale_matches_recipient_spread():
    rng = np.random.default_rng(2)
    XA = rng.standard_normal((400, 12))
    XB = 5 * rng.standard_normal((400, 12))
    for fit in (align.fit_procrustes(XA, XB), align.fit_random_rotation(XA, XB, rng), align.fit_identity(XA, XB)):
        mapped = fit(XA)
        assert np.isclose(np.linalg.norm(mapped - mapped.mean(0)), np.linalg.norm(XB - XB.mean(0)), rtol=1e-6)


def test_shuffled_fit_fails_on_held_out():
    rng = np.random.default_rng(3)
    XA = rng.standard_normal((2000, 8))
    Q = align.random_semi_orthogonal(8, 8, rng)
    XB = XA @ Q.T
    good = align.fit_procrustes(XA[:1000], XB[:1000])
    bad = align.fit_shuffled(XA[:1000], XB[:1000], rng)
    err_good = np.linalg.norm(good(XA[1000:]) - XB[1000:])
    err_bad = np.linalg.norm(bad(XA[1000:]) - XB[1000:])
    assert err_good < 1e-6 and err_bad > 10


def test_pca_full_rank_equals_full_procrustes():
    rng = np.random.default_rng(4)
    XA = rng.standard_normal((300, 10))
    XB = rng.standard_normal((300, 10)) + XA
    full = align.fit_procrustes(XA, XB)
    pca = align.fit_pca_procrustes(XA, XB, 10)
    assert np.allclose(full(XA), pca(XA), atol=1e-8)


def test_compose_equals_sequential():
    rng = np.random.default_rng(5)
    XA, XB, XC = (rng.standard_normal((200, d)) for d in (6, 8, 7))
    ab = align.fit_procrustes(XA, XB)
    bc = align.fit_procrustes(XB, XC)
    chain = align.compose(ab, bc)
    assert np.allclose(chain(XA), bc(ab(XA)), atol=1e-10)


def test_matches_rule():
    assert matches(" Paris, the capital", "Paris")
    assert matches(" the Netherlands.", "Netherlands")
    assert matches(" French-speaking", "French")
    assert not matches(" Parisian", "Paris")
    assert not matches(" in Paris", "Paris")
    assert matches(" New York City", "New York")
    assert not matches(" New Delhi", "New York")
    assert matches(" BBC", "bbc")


def test_bootstrap():
    v = np.r_[np.ones(50), np.zeros(50)]
    ci = bootstrap_mean_ci(v, groups=np.arange(100) // 2)
    assert ci["lo"] < 0.5 < ci["hi"] and ci["n"] == 100
    r = bootstrap_ratio_ci(v * 0.5 > 0.4, v > 0)
    assert np.isclose(r["ratio"], 1.0)


def test_mknn_identical_is_one():
    X = np.random.default_rng(6).standard_normal((100, 5))
    assert mknn(X, X @ np.diag([1, 1, 1, 1, 1.0])) == 1.0


def test_svd_fallback_matches_default(monkeypatch):
    import numpy as np
    from lab import align
    rng = np.random.default_rng(0)
    XA, XB = rng.normal(size=(300, 20)), rng.normal(size=(300, 16))
    ref = align.fit_procrustes(XA, XB)
    real = np.linalg.svd

    def failing(*a, **k):
        raise np.linalg.LinAlgError("SVD did not converge")
    monkeypatch.setattr(np.linalg, "svd", failing)
    before = align.SVD_FALLBACKS[0]
    alt = align.fit_procrustes(XA, XB)
    monkeypatch.setattr(np.linalg, "svd", real)
    assert align.SVD_FALLBACKS[0] == before + 1
    assert np.allclose(ref.W, alt.W, atol=1e-10)
