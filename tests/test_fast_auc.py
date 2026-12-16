import numpy as np
from sklearn.metrics import roc_auc_score
from experiments.r1x_chen2_score import fast_auc


def test_fast_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.integers(0, 2, 200); y[:2] = [0, 1]
        s = np.round(rng.normal(size=200) + y, 1)  # rounding creates ties
        assert abs(fast_auc(y, s) - roc_auc_score(y, s)) < 1e-12
