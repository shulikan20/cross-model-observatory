"""S5 (docs/47_question_S5.md).   python analysis/s5_verdict.py"""
import sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np
from s4_verdict import C, F, rel
from src.twins import whole
from t1_pairs import tokenizer


def table(f, W):
    """Per fact: real, invented same answer, invented other answer."""
    Z = dict(np.load(f)); hit = np.zeros(len(Z["fact"]))
    for i, x in enumerate(Z["fact"]): r = rel[x]; n = len(C[r]); v = np.where(W[r], Z["lp"][i, :n], -np.inf); hit[i] = v[C[r].index(F[x]["answer"])] == v.max()
    H = hit.reshape(-1, 7); K = Z["word"].reshape(-1, 7); assert (K == [-3] * 3 + [-4] * 3 + [-2]).all(); u = Z["fact"][::7]; m = ~np.isin(rel[u], ["P176", "P178"]); return np.c_[H[:, 6], H[:, :3].mean(1), H[:, 3:6].mean(1)][m]


def split(A, B, D, n=2000):
    """Early share, late share, 95% interval of their difference."""
    e, l = B - A, D - B; f = lambda i: (e[i, 1].mean() / e[i, 0].mean(), l[i, 1].mean() / l[i, 0].mean()); rng = np.random.default_rng(0); b = np.array([f(rng.integers(0, len(e), len(e))) for _ in range(n)]); return f(slice(None)), np.quantile(b[:, 0] - b[:, 1], [.025, .975]), (e[:, 0].mean(), l[:, 0].mean())


if __name__ == "__main__":
    W, _ = whole(tokenizer()); P = [f"runs/S5_steps/EleutherAI__pythia-1.4b@step{s}.npz" for s in (3000, 12000)] + ["runs/S3_invent/EleutherAI__pythia-1.4b.npz"]; T = [table(p, W) for p in P]
    for p, X in zip(P, T): print(f"{p.split('__')[1]:32s} n {len(X)} real {X[:, 0].mean():.3f} | invented {X[:, 1].mean():.3f} | invented, other answer {X[:, 2].mean():.3f}")
    (e, l), ci, g = split(*T); print(f"gains {g[0]:.3f} {g[1]:.3f} | share early {e:.2f}, late {l:.2f}, difference [{ci[0]:.2f} {ci[1]:.2f}] ->", "UNREADABLE" if min(g) < .05 else "SUPPORTED" if e >= 2 * l and ci[0] > 0 else "REFUTED" if e <= l else "OPEN")
