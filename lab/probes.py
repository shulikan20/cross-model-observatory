"""Linear probes with validation-chosen regularisation, evaluated by AUROC on held-out facts."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def fit_probe(Xtr, ytr, Xva, yva, n_pca=256, Cs=(0.001, 0.01, 0.1, 1.0), seed=0):
    """Standardise -> PCA(n_pca, fit on train) -> logistic regression; C picked by val AUROC."""
    sc = StandardScaler().fit(Xtr)
    k = min(n_pca, Xtr.shape[1], Xtr.shape[0] - 1)
    pca = PCA(k, random_state=seed).fit(sc.transform(Xtr))
    f = lambda X: pca.transform(sc.transform(X))  # noqa: E731
    Ztr, Zva = f(Xtr), f(Xva)
    best = None
    for C in Cs:
        clf = LogisticRegression(C=C, max_iter=2000).fit(Ztr, ytr)
        auc = roc_auc_score(yva, clf.decision_function(Zva))
        if best is None or auc > best[0]:
            best = (auc, C, clf)
    auc, C, clf = best
    return dict(val_auc=float(auc), C=C, predict=lambda X: clf.decision_function(f(X)))


def auc_ci(y, score, groups=None, n_boot=2000, seed=0):
    y = np.asarray(y)
    s = np.asarray(score)
    rng = np.random.default_rng(seed)
    n = len(y)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        boots.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return dict(auc=float(roc_auc_score(y, s)), lo=float(lo), hi=float(hi), n=int(n), pos_rate=float(y.mean()))


def paired_auc_diff_ci(y, s1, s2, n_boot=2000, seed=0):
    y, s1, s2 = map(np.asarray, (y, s1, s2))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], s1[i]) - roc_auc_score(y[i], s2[i]))
    lo, hi = np.quantile(d, [0.025, 0.975])
    return dict(diff=float(roc_auc_score(y, s1) - roc_auc_score(y, s2)), lo=float(lo), hi=float(hi))
