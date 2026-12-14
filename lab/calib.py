"""Permutation null-calibration of representational similarity (Gröger, Wen, Brbic, ICML 2026, eqs. 9, 10, 12),
plus the metrics GC-1 uses. All inputs are float64 arrays with aligned rows (items).

calibrate(s_obs, null, alpha, s_max) -> dict(tau, p, s_cal)
  tau   = the ceil((1-alpha)(K+1))-th order statistic of {s_obs} ∪ null
  p     = (1 + #{null >= s_obs}) / (K + 1)
  s_cal = max((s_obs - tau) / (s_max - tau), 0)
"""
import math

import numpy as np
from scipy.stats import rankdata


def calibrate(s_obs, null, alpha=0.05, s_max=1.0):
    null = np.asarray(null, np.float64)
    K = len(null)
    allv = np.sort(np.r_[s_obs, null])
    tau = float(allv[math.ceil((1 - alpha) * (K + 1)) - 1])
    p = float((1 + np.sum(null >= s_obs)) / (K + 1))
    s_cal = max((s_obs - tau) / (s_max - tau), 0.0) if s_max > tau else 0.0
    return dict(s=float(s_obs), tau=tau, p=p, s_cal=float(s_cal))


def holm(ps):
    """Holm-adjusted p-values (same order as input)."""
    ps = np.asarray(ps, np.float64); m = len(ps); o = np.argsort(ps)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(run, 1.0)
    return adj


def _unit(X):
    X = X - X.mean(0)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def rdm(X):
    U = _unit(X)
    return 1 - U @ U.T


def tri(D):
    return D[np.triu_indices(len(D), 1)]


def spearman_vec(a, b):
    ra, rb = rankdata(a), rankdata(b)
    ra -= ra.mean(); rb -= rb.mean()
    return float(ra @ rb / math.sqrt((ra @ ra) * (rb @ rb)))


def rsa(Dx, Dy):
    return spearman_vec(tri(Dx), tri(Dy))


def partial_rsa(Dx, Dy, Dz):
    rx, ry, rz = rankdata(tri(Dx)), rankdata(tri(Dy)), rankdata(tri(Dz))
    A = np.c_[np.ones_like(rz), rz]
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(ex @ ey / math.sqrt((ex @ ex) * (ey @ ey)))


def gram(X):
    X = X - X.mean(0)
    return X @ X.T


def cka_gram(Kx, Ky):
    """Linear CKA from (uncentred-input) Gram matrices of centred features: HSIC(K,L)/sqrt(HSIC(K,K)HSIC(L,L))."""
    n = len(Kx); H = np.eye(n) - 1.0 / n
    Kc, Lc = H @ Kx @ H, H @ Ky @ H
    return float((Kc * Lc).sum() / math.sqrt((Kc * Kc).sum() * (Lc * Lc).sum()))


def knn_sets(D, k):
    D = D.copy(); np.fill_diagonal(D, np.inf)
    return np.argsort(D, axis=1, kind="stable")[:, :k]


def mknn(Dx, Dy, k):
    """Mean fraction of shared k nearest neighbours (Huh et al. mutual kNN)."""
    a, b = knn_sets(Dx, k), knn_sets(Dy, k)
    return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(a))]))


def perm_matrix_null(stat, Dy, perms):
    """Null for a statistic of (Dy permuted): permute items of Dy (rows and columns together)."""
    return [stat(Dy[np.ix_(p, p)]) for p in perms]
