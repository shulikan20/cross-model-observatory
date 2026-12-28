"""The new analysis must give S2's and S3's published numbers from their stored scores (skipped where the raw files are missing)."""
import glob, os, sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np, pytest
def test_same_numbers_as_before():
    if not glob.glob("runs/S2_swap/*pythia-1.4b.npz") or not glob.glob("runs/S3_invent/*pythia-1.4b.npz"): pytest.skip("raw scores not here")
    from s4_verdict import rows, shares
    from src.twins import whole
    from t1_pairs import tokenizer
    W, _ = whole(tokenizer()); X = []
    for n in ("160m", "1.4b"):
        a, b = (dict(np.load(f"runs/{d}/EleutherAI__pythia-{n}.npz")) for d in ("S2_swap", "S3_invent")); m = b["word"] != -2; X.append(rows(*[np.concatenate([a[k], b[k][m]]) for k in ("lp", "fact", "word")], W)[1])
    g, s, ci = shares(*X); assert np.allclose(np.round(s, 2), [.59, -.06, .18, -.11]) and abs(ci[0][0] - .53) < .015 and abs(X[1][:, 0].mean() - .434) < .001
