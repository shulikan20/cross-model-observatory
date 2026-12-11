"""Scoring rule, bootstrap CIs and geometric similarity (mKNN, linear CKA)."""
from __future__ import annotations

import re

import numpy as np

_ARTICLE = re.compile(r"^(the|a|an)\s+")


def normalize(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def matches(continuation: str, answer: str) -> bool:
    """Greedy continuation counts as producing `answer` if, after normalisation and
    stripping one leading article, it starts with the answer at a word boundary."""
    c = normalize(continuation)
    a = normalize(answer)
    c2 = _ARTICLE.sub("", c, count=1)
    for cand in (c, c2):
        if cand.startswith(a) and (len(cand) == len(a) or not cand[len(a)].isalnum()):
            return True
    return False


def bootstrap_mean_ci(values, groups=None, n_boot=10000, seed=0, alpha=0.05):
    """Mean with percentile CI, resampling clusters (`groups`, e.g. subjects) if given."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return dict(mean=float("nan"), lo=float("nan"), hi=float("nan"), n=0)
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = rng.integers(0, len(v), size=(n_boot, len(v)))
        boots = v[idx].mean(1)
    else:
        g = np.asarray(groups)
        uniq, inv = np.unique(g, return_inverse=True)
        sums = np.bincount(inv, weights=v, minlength=len(uniq))
        cnts = np.bincount(inv, minlength=len(uniq)).astype(float)
        idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
        boots = sums[idx].sum(1) / cnts[idx].sum(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return dict(mean=float(v.mean()), lo=float(lo), hi=float(hi), n=int(len(v)))


def bootstrap_ratio_ci(num, den, groups=None, n_boot=10000, seed=0, alpha=0.05):
    """Paired bootstrap of mean(num)/mean(den) over the same swaps (clustered by group)."""
    a = np.asarray(num, float)
    b = np.asarray(den, float)
    rng = np.random.default_rng(seed)
    if groups is None:
        groups = np.arange(len(a))
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    sa = np.bincount(inv, weights=a, minlength=len(uniq))
    sb = np.bincount(inv, weights=b, minlength=len(uniq))
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    with np.errstate(divide="ignore", invalid="ignore"):
        boots = sa[idx].sum(1) / sb[idx].sum(1)
    boots = boots[np.isfinite(boots)]
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return dict(ratio=float(a.sum() / b.sum()) if b.sum() else float("nan"), lo=float(lo), hi=float(hi))


def mknn(X, Y, k=10):
    """Mutual k-nearest-neighbour alignment (Huh et al. 2024): mean overlap of kNN sets."""
    def knn(Z):
        Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
        S = Z @ Z.T
        np.fill_diagonal(S, -np.inf)
        return np.argsort(-S, axis=1)[:, :k]
    a, b = knn(np.asarray(X, float)), knn(np.asarray(Y, float))
    return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(a))]))


def linear_cka(X, Y):
    X = np.asarray(X, float) - np.mean(X, 0)
    Y = np.asarray(Y, float) - np.mean(Y, 0)
    hsic = np.linalg.norm(X.T @ Y) ** 2
    return float(hsic / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))
