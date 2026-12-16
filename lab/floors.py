"""Floor ladder helpers (docs/r1_protocol.md): donors and maps that keep only part of the information under test.

  R_stats   ppmi_vectors(ids_docs, ...)  static PPMI-SVD token vectors from window co-occurrence counts
  R_map     global_shuffle_moments(M, da)  moment matrix of [a, b, 1] after a global pairing shuffle
            (exact in expectation: the cross block becomes mu_a mu_b^T; within-block moments are unchanged)
  E         floor_ratio(e_floor, e_trained)  and  normalised_effect(m, m_floor, m_ceiling)

All maths in float64. Used by experiments/r1x_chen_ppmi.py (R1-X-1c) and r1x_chen_extra.py (global shuffle).
"""
import numpy as np
import scipy.sparse as sp


def cooccurrence(ids_docs, vocab_ids, window=5, chunk_docs=2000):
    """Symmetric window co-occurrence counts over token-id documents restricted to `vocab_ids`
    (ids outside are skipped but still occupy positions). Returns a (V, V) csr matrix, V = len(vocab_ids)."""
    vocab_ids = np.asarray(vocab_ids, dtype=np.int64)
    V = len(vocab_ids)
    remap = -np.ones(int(max(vocab_ids.max(), max((int(d.max()) for d in ids_docs if len(d)), default=0))) + 1, np.int64)
    remap[vocab_ids] = np.arange(V)
    M = sp.csr_matrix((V, V), dtype=np.float64)
    buf = []
    for n, x in enumerate(ids_docs):
        r = remap[np.asarray(x, dtype=np.int64)]
        for d in range(1, window + 1):
            a, b = r[:-d], r[d:]
            ok = (a >= 0) & (b >= 0)
            buf.append(a[ok] * V + b[ok]); buf.append(b[ok] * V + a[ok])
        if (n + 1) % chunk_docs == 0 or n == len(ids_docs) - 1:
            codes = np.concatenate(buf) if buf else np.zeros(0, np.int64); buf = []
            u, c = np.unique(codes, return_counts=True)
            M = M + sp.csr_matrix((c.astype(np.float64), (u // V, u % V)), shape=(V, V))
    return M


def ppmi(M, cds=0.75):
    """Positive PMI with context-distribution smoothing (Levy et al. 2015): log p(w,c) / (p(w) p_cds(c)), clipped at 0."""
    M = sp.coo_matrix(M)
    tot = M.sum()
    rs = np.asarray(M.sum(1)).ravel()
    cs = np.asarray(M.sum(0)).ravel() ** cds
    cs = cs / cs.sum()
    pmi = np.log(M.data / tot) - np.log(rs[M.row] / tot) - np.log(cs[M.col])
    k = pmi > 0
    return sp.csr_matrix((pmi[k], (M.row[k], M.col[k])), shape=M.shape)


def ppmi_vectors(ids_docs, n_vocab_total, top=20000, window=5, k=256, cds=0.75):
    """-> (E, info): E is (n_vocab_total, k) with U sqrt(S) rows for the `top` most frequent ids, zeros elsewhere."""
    from scipy.sparse.linalg import svds
    freq = np.bincount(np.concatenate([np.asarray(d, np.int64) for d in ids_docs]), minlength=n_vocab_total)
    vocab = np.argsort(-freq, kind="stable")[:top]
    P = ppmi(cooccurrence(ids_docs, vocab, window), cds)
    U, S, _ = svds(P, k=min(k, top - 1))
    E = np.zeros((n_vocab_total, U.shape[1]))
    E[vocab] = U * np.sqrt(S)
    return E, dict(coverage=float(freq[vocab].sum() / freq.sum()), nnz=int(P.nnz), n_tokens=int(freq.sum()))


def global_shuffle_moments(M, da):
    """M: normalised second moments of z = [a (da), b (db), 1]. Returns the moments expected when the a-b pairing is
    a uniformly random permutation over all tokens: E[a b^T] = mu_a mu_b^T; everything else unchanged."""
    M = np.array(M, dtype=np.float64, copy=True)
    db = M.shape[0] - da - 1
    mu_a, mu_b = M[:da, -1], M[da:da + db, -1]
    M[:da, da:da + db] = np.outer(mu_a, mu_b)
    M[da:da + db, :da] = M[:da, da:da + db].T
    return M


def normalised_effect(m, m_floor, m_ceiling):
    """E = (M - Mf) / (Mc - Mf)."""
    return (m - m_floor) / (m_ceiling - m_floor)


def floor_ratio(e_floor, e_trained):
    return float(e_floor / e_trained) if e_trained != 0 else float("nan")
