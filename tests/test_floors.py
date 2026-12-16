import numpy as np

from lab import floors


def test_cooccurrence_counts_by_hand():
    docs = [np.array([0, 1, 2, 1])]
    M = floors.cooccurrence(docs, [0, 1, 2], window=1).toarray()
    # adjacent pairs: (0,1), (1,2), (2,1) -> symmetric counts
    want = np.array([[0, 1, 0], [1, 0, 2], [0, 2, 0]], float)
    assert np.array_equal(M, want)


def test_cooccurrence_skips_out_of_vocab_but_keeps_positions():
    docs = [np.array([0, 9, 1])]
    assert floors.cooccurrence(docs, [0, 1], window=1).sum() == 0
    assert floors.cooccurrence(docs, [0, 1], window=2).toarray()[0, 1] == 1


def test_ppmi_matches_dense_formula():
    rng = np.random.default_rng(0)
    C = rng.integers(0, 5, (6, 6)).astype(float); C = C + C.T
    P = floors.ppmi(C, cds=1.0).toarray()
    tot = C.sum(); pw = C.sum(1) / tot; pc = C.sum(0) / tot
    with np.errstate(divide="ignore"):
        want = np.maximum(np.log(C / tot) - np.log(pw)[:, None] - np.log(pc)[None, :], 0)
    want[C == 0] = 0
    assert np.allclose(P, want)


def test_global_shuffle_moments_equal_empirical_shuffle():
    rng = np.random.default_rng(1)
    n, da, db = 20000, 3, 2
    a = rng.normal(size=(n, da)) + 1.0
    b = a[:, :db] * 0.8 + rng.normal(size=(n, db)) - 0.5
    z = np.c_[a, b, np.ones(n)]
    M = z.T @ z / n
    G = floors.global_shuffle_moments(M, da)
    zs = np.c_[a, b[rng.permutation(n)], np.ones(n)]
    assert np.allclose(G, zs.T @ zs / n, atol=0.05)
    assert np.allclose(G[:da, :da], M[:da, :da]) and np.allclose(G[da:, da:], M[da:, da:])
