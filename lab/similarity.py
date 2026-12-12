"""Representation-similarity measures for phase 2 (float64 numpy). Every function takes row-aligned
matrices: row i of X and row i of Y describe the same stimulus in two models (or layers).

  linear_cka, mknn       (lab.metrics, re-exported)
  rsa                    Spearman correlation of the two representational dissimilarity matrices
  svcca                  mean canonical correlation after SVD reduction (fit on train rows, scored on test rows)
  gcpa                   generalised Procrustes: a shared space for >= 2 models, with per-dimension sharedness
  offset_consistency     how consistently a relation is one vector offset (head -> tail) in a space
  sink_mask              rows to drop: norm > ratio x median (attention-sink / outlier states, D-012b, D-014)
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from .align import fit_procrustes, svd_robust
from .metrics import linear_cka, mknn  # noqa: F401


def sink_mask(X, ratio=5.0):
    n = np.linalg.norm(np.asarray(X, float), axis=1)
    return n <= ratio * np.median(n)


def _rdm(X):
    X = np.asarray(X, float)
    X = X - X.mean(0)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return 1.0 - Xn @ Xn.T  # cosine distance


def rsa(X, Y):
    a, b = _rdm(X), _rdm(Y)
    iu = np.triu_indices(len(a), 1)
    return float(spearmanr(a[iu], b[iu])[0])


def _reduce(X, k):
    U, S, Vt = svd_robust(X - X.mean(0))
    return Vt[:k]


def svcca(X, Y, train, test, k=20):
    """SVD to k dims (fit on train), CCA on train, mean canonical correlation on held-out test rows."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    mx, my = X[train].mean(0), Y[train].mean(0)
    Px, Py = _reduce(X[train], k), _reduce(Y[train], k)
    a, b = (X[train] - mx) @ Px.T, (Y[train] - my) @ Py.T

    def whiten(Z):
        C = Z.T @ Z / len(Z) + 1e-6 * np.eye(Z.shape[1])
        w, V = np.linalg.eigh(C)
        return V @ np.diag(w ** -0.5) @ V.T
    Wa, Wb = whiten(a), whiten(b)
    U, S, Vt = svd_robust((a @ Wa).T @ (b @ Wb) / len(a))
    A, B = Wa @ U, Wb @ Vt.T
    ta, tb = ((X[test] - mx) @ Px.T) @ A, ((Y[test] - my) @ Py.T) @ B
    cors = [np.corrcoef(ta[:, i], tb[:, i])[0, 1] for i in range(k)]
    return float(np.nanmean(cors)), np.array(cors)


def gcpa(Xs, k=None, n_iter=20, train=None):
    """Generalised Procrustes over models with different widths. Each X_m is centred, reduced to k PCs
    (k <= min width), scaled to unit Frobenius norm, then rotated iteratively towards the consensus mean.
    Returns dict: rotated (list of n x k), consensus (n x k), and per-dimension sharedness = fraction of
    each consensus dimension's variance that is common to all models (1 = identical across models)."""
    Xs = [np.asarray(X, float) for X in Xs]
    n = len(Xs[0])
    tr = np.arange(n) if train is None else np.asarray(train)
    k = k or min(min(X.shape[1] for X in Xs), len(tr) - 1)
    Zs, projs = [], []
    for X in Xs:
        mu = X[tr].mean(0)
        P = _reduce(X[tr], k)
        Z = (X - mu) @ P.T
        Z = Z / np.linalg.norm(Z[tr])
        Zs.append(Z)
        projs.append((mu, P))
    Rs = [np.eye(k) for _ in Zs]
    for _ in range(n_iter):
        G = np.mean([Z[tr] @ R for Z, R in zip(Zs, Rs)], 0)
        Rs = []
        for Z in Zs:
            U, S, Vt = svd_robust(Z[tr].T @ G)
            Rs.append(U @ Vt)
    rot = [Z @ R for Z, R in zip(Zs, Rs)]
    G = np.mean([r[tr] for r in rot], 0)
    # principal axes of the consensus; sharedness per axis = var(consensus) / mean var(individual)
    U, S, Vt = svd_robust(G - G.mean(0))
    cons_axes = Vt
    proj_ind = [(r[tr] - r[tr].mean(0)) @ cons_axes.T for r in rot]
    proj_g = (G - G.mean(0)) @ cons_axes.T
    shared = proj_g.var(0) / np.mean([p.var(0) for p in proj_ind], 0)
    return dict(rotated=rot, consensus=G, axes=cons_axes, sharedness=shared, k=k)


def offset_consistency(H, T):
    """H, T: heads and tails of one relation (rows aligned). Mean cosine between each pair's offset and the
    mean offset of the other pairs (leave-one-out). 1 = the relation is a single vector offset."""
    D = np.asarray(T, float) - np.asarray(H, float)
    out = []
    for i in range(len(D)):
        m = np.delete(D, i, 0).mean(0)
        out.append(D[i] @ m / (np.linalg.norm(D[i]) * np.linalg.norm(m) + 1e-12))
    return float(np.mean(out))


def procrustes_heldout_r2(XA, XB, train, test):
    """Functional-lite companion: Procrustes fit on train rows, R^2 of predicting B's centred test rows."""
    M = fit_procrustes(np.asarray(XA, float)[train], np.asarray(XB, float)[train])
    P = M(np.asarray(XA, float)[test])
    Y = np.asarray(XB, float)[test]
    return float(1 - ((P - Y) ** 2).sum() / ((Y - np.asarray(XB, float)[train].mean(0)) ** 2).sum())
