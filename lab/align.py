"""Linear maps between hidden-state spaces (float64 numpy). Rows are samples.

Plato's Key map: x_B_hat = mu_B + s * R (x_A - mu_A), with R the orthogonal
Procrustes solution on centred keys and s one global scale.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LinearMap:
    mu_a: np.ndarray
    mu_b: np.ndarray
    W: np.ndarray  # (d_b, d_a); applied as (x - mu_a) @ W.T
    kind: str = "procrustes"

    def __call__(self, XA):
        return self.mu_b + (np.asarray(XA, float) - self.mu_a) @ self.W.T


def procrustes_R(Xa_c, Xb_c):
    """argmin_R ||Xb_c - Xa_c R^T||_F over (semi-)orthogonal R (d_b x d_a)."""
    M = Xb_c.T @ Xa_c  # (d_b, d_a)
    U, _, Vt = svd_robust(M)
    return U @ Vt


SVD_FALLBACKS = [0]


def svd_robust(M):
    """Thin SVD. LAPACK's divide-and-conquer driver (gesdd, numpy's default) occasionally fails to
    converge on finite matrices; fall back to the slower QR-iteration driver (gesvd) in that case."""
    try:
        return np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError:
        import scipy.linalg
        if not np.all(np.isfinite(M)):
            raise
        SVD_FALLBACKS[0] += 1
        return scipy.linalg.svd(M, full_matrices=False, lapack_driver="gesvd")


def spread_scale(Xa_c, Xb_c, R):
    """Global scale matching the mapped cloud's spread to the recipient's (Frobenius)."""
    return float(np.linalg.norm(Xb_c) / np.linalg.norm(Xa_c @ R.T))


def ls_scale(Xa_c, Xb_c, R):
    """Least-squares optimal scale for a fixed R."""
    P = Xa_c @ R.T
    return float(np.sum(P * Xb_c) / np.sum(P * P))


def fit_procrustes(XA, XB, scale="spread"):
    XA = np.asarray(XA, float)
    XB = np.asarray(XB, float)
    mu_a, mu_b = XA.mean(0), XB.mean(0)
    Xa_c, Xb_c = XA - mu_a, XB - mu_b
    R = procrustes_R(Xa_c, Xb_c)
    s = spread_scale(Xa_c, Xb_c, R) if scale == "spread" else ls_scale(Xa_c, Xb_c, R)
    return LinearMap(mu_a, mu_b, s * R, kind=f"procrustes_{scale}")


def random_semi_orthogonal(d_b, d_a, rng):
    """Haar-random (semi-)orthogonal d_b x d_a matrix."""
    G = rng.standard_normal((max(d_a, d_b), min(d_a, d_b)))
    Q, Rr = np.linalg.qr(G)
    Q = Q * np.sign(np.diag(Rr))
    return Q if d_b >= d_a else Q.T


def fit_random_rotation(XA, XB, rng):
    """Control: same centring and spread scale, random (semi-)orthogonal R."""
    XA = np.asarray(XA, float)
    XB = np.asarray(XB, float)
    mu_a, mu_b = XA.mean(0), XB.mean(0)
    R = random_semi_orthogonal(XB.shape[1], XA.shape[1], rng)
    s = spread_scale(XA - mu_a, XB - mu_b, R)
    return LinearMap(mu_a, mu_b, s * R, kind="random_rotation")


def fit_shuffled(XA, XB, rng):
    """Control: Procrustes fit after permuting the pairing between donor and recipient rows."""
    perm = rng.permutation(len(XA))
    m = fit_procrustes(np.asarray(XA)[perm], XB)
    m.kind = "shuffled_fit"
    return m


def fit_identity(XA, XB):
    """Control: no rotation. Donor's centred state padded/truncated to d_b, spread-scaled."""
    XA = np.asarray(XA, float)
    XB = np.asarray(XB, float)
    mu_a, mu_b = XA.mean(0), XB.mean(0)
    d_b, d_a = XB.shape[1], XA.shape[1]
    R = np.eye(d_b, d_a)
    s = spread_scale(XA - mu_a, XB - mu_b, R)
    return LinearMap(mu_a, mu_b, s * R, kind="unmapped")


def fit_ridge(XA, XB, alpha=1.0):
    """Secondary comparison: centred ridge regression A->B."""
    XA = np.asarray(XA, float)
    XB = np.asarray(XB, float)
    mu_a, mu_b = XA.mean(0), XB.mean(0)
    A, B = XA - mu_a, XB - mu_b
    W = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ B).T
    return LinearMap(mu_a, mu_b, W, kind=f"ridge_{alpha}")


def fit_pca_procrustes(XA, XB, k):
    """Plato's Key compression: keep top-k PCs of each side, rotate in PC space,
    recipient's other components set to their training mean (i.e. zero after centring)."""
    XA = np.asarray(XA, float)
    XB = np.asarray(XB, float)
    mu_a, mu_b = XA.mean(0), XB.mean(0)
    Xa_c, Xb_c = XA - mu_a, XB - mu_b
    Pa = svd_robust(Xa_c)[2][:k]  # (k, d_a)
    Pb = svd_robust(Xb_c)[2][:k]  # (k, d_b)
    Za, Zb = Xa_c @ Pa.T, Xb_c @ Pb.T
    Rk = procrustes_R(Za, Zb)
    s = float(np.linalg.norm(Zb) / np.linalg.norm(Za @ Rk.T))
    W = Pb.T @ (s * Rk) @ Pa  # (d_b, d_a)
    return LinearMap(mu_a, mu_b, W, kind=f"pca{k}")


def compose(m_ab: LinearMap, m_bc: LinearMap) -> LinearMap:
    """Chained map A->B->C as a single affine map."""
    W = m_bc.W @ m_ab.W
    mu_b_shift = m_ab.mu_b - m_bc.mu_a  # A's map lands at mu_b; C's map centres at its own mu_a (=B mean)
    # x_C = mu_c + W_bc (mu_b_ab + W_ab (x - mu_a) - mu_a_bc)
    out = LinearMap(m_ab.mu_a, m_bc.mu_b + m_bc.W @ mu_b_shift, W, kind="chain")
    return out
