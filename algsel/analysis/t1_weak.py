"""T1b: at equal confidence of a model A, does agreement of a model B speak for or against A's answer?   python analysis/t1_weak.py"""
import glob, re, sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np
from src.idk import auc
from src.twins import OUT, facts, whole
from t1_pairs import load, tokenizer
DROP = "P37 P1412 P364 P407 P101 P190 P937 P127".split()   # several answers can be true


def fit(X, y, ridge=1.):
    X = np.c_[X, np.ones(len(X))]; w = np.zeros(X.shape[1]); R = np.eye(len(w)) * ridge; R[-1, -1] = 0
    for _ in range(30): p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30))); w += np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + R, X.T @ (y - p) - R @ w)
    return w


def cv(X, y, fold, k=5):
    """Held-out score of a logistic regression, facts split at random; features are standardised first."""
    X = (X - X.mean(0)) / X.std(0); s = np.zeros(len(y))
    for f in range(k): w = fit(X[fold != f], y[fold != f]); s[fold == f] = X[fold == f] @ w[:-1] + w[-1]
    return s, fit(X, y)


def matched(agree, right, conf, bins=10):
    """Accuracy of A where B agrees minus where it does not, within tenths of A's confidence."""
    e = np.quantile(conf, np.linspace(0, 1, bins + 1)); b = np.clip(np.searchsorted(e, conf, "right") - 1, 0, bins - 1); d = [(right[(b == k) & agree].mean() - right[(b == k) & ~agree].mean(), (b == k).sum()) for k in range(bins) if ((b == k) & agree).any() and ((b == k) & ~agree).any()]
    return np.average([x for x, _ in d], weights=[n for _, n in d])


if __name__ == "__main__":
    F, C = facts(); W, keep = whole(tokenizer()); rel = np.array([x["relation"] for x in F])[keep]; ok = ~np.isin(rel, DROP); M = {}
    for f in glob.glob(f"{OUT}/allenai*.npz"):
        r, s, q = re.search(r"DataDecide-(.*)-(\d+[MB])@step\d+-seed-(.*)\.npz", f).groups(); p, y, c, L = load(f, F, C, W, keep); M[r, s, q] = (p[ok], y[ok], c[ok], L[ok])
    n = ok.sum(); ix = np.arange(n); fold = np.random.default_rng(0).integers(0, 5, n); print(n, "facts")
    for A in [("c4", "1B"), ("dolma1_7", "1B"), ("c4", "300M"), ("dolma1_7", "300M"), ("c4", "90M"), ("dolma1_7", "90M")]:
        p, y, c, L = M[(*A, "default")]; own = np.log(c) - np.log1p(-np.clip(c, 0, 1 - 1e-6)); s0, _ = cv(own[:, None], y, fold); print(f"\nA = {A}: right {y.mean():.3f}, own confidence AUC {auc(own[y], own[~y]):.3f}\n  B                     B right  agrees | A right if B agrees, not | same at equal confidence | weight of B's view | AUC with B")
        for r in ("c4", "dolma1_7"):
            for s in ("4M", "10M", "20M", "90M", "300M", "1B"):
                if (r, s) == A: continue
                P, Y, _, LB = M[r, s, "default"]; ag = P == p; v = LB[ix, p]; sc, w = cv(np.c_[own, v], y, fold); print(f"  {r:9s} {s:5s} {Y.mean():.3f} {ag.mean():.3f} | {y[ag].mean():.3f} {y[~ag].mean():.3f} | {matched(ag, y, own):+.3f} | {w[1]:+.2f} | {auc(sc[y], sc[~y]):.3f}")
