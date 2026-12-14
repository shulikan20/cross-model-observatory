import numpy as np

from experiments.p2_geo_calib import calib_cell, i2c_counts, metrics, prep, vperm
from lab.calib import calibrate, holm


def test_calibrate_basic():
    null = np.linspace(0, 0.1, 99)
    r = calibrate(0.5, null, alpha=0.05)
    assert r["p"] == 1 / 100 and r["s_cal"] > 0
    assert abs(r["s_cal"] - (0.5 - r["tau"]) / (1 - r["tau"])) < 1e-12
    r = calibrate(0.05, null, alpha=0.05)
    assert r["s_cal"] == 0.0 and r["p"] > 0.05


def test_holm():
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_identity_and_rotation_invariance():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 12))
    Q, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    a, b = prep(X), prep(X @ Q * 3.0)
    m = metrics(vperm(a, np.arange(30)), b)
    assert m["rsa"] > 0.999 and m["cka"] > 0.999 and m["mknn5"] == 1.0


def test_permutation_null_type1():
    """Independent data: calibrated p < 0.05 in roughly 5% of trials (super-uniform)."""
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(60):
        v, l = prep(rng.normal(size=(15, 8))), prep(rng.normal(size=(15, 8)))
        perms = [rng.permutation(15) for _ in range(99)]
        r = calib_cell(v, [l, l], perms, None, 1)
        hits += r["rsa"]["p"] < 0.05
    assert hits <= 8


def test_i2c_detects_shared_class_structure():
    rng = np.random.default_rng(2)
    C = rng.normal(size=(12, 16))
    labels = np.repeat(np.arange(12), 10)
    E = C[labels] + 0.3 * rng.normal(size=(120, 16))
    cnt = i2c_counts(E, labels, list(range(12)))
    assert cnt.sum() == 120 * 5 and np.all(np.diag(cnt) == 0)
    v, l = prep(C), prep(C + 0.05 * rng.normal(size=C.shape))
    perms = [rng.permutation(12) for _ in range(199)]
    r = calib_cell(v, [l, l], perms, None, 1, (cnt, 5))
    assert r["i2c"]["s"] > 0.8 and r["i2c"]["p"] < 0.05


def test_relations_folds_match_original_2v2():
    from experiments.p2_relations import two_v_two_pairs
    from experiments.p2_relations_calib import Folds
    rng = np.random.default_rng(3)
    a_s, b_s = rng.normal(size=(6, 8, 10)), rng.normal(size=(4, 8, 10))
    M = rng.normal(size=(10, 7))
    a_d, b_d = a_s @ M + 0.5 * rng.normal(size=(6, 8, 7)), b_s @ M + 0.5 * rng.normal(size=(4, 8, 7))
    ref = two_v_two_pairs(a_s, b_s, a_d, b_d)
    new = Folds(a_s, b_s).score(a_d, b_d, np.arange(8))
    assert all(abs(ref[k] - new[k]) < 1e-12 for k in ref)
