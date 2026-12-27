"""S1: how much of the gain in fact accuracy with size is also there for made-up names?   python analysis/s1_split.py recipe ..."""
import glob, sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np


def cue(q, hit, word):
    """One fact: swaps in order, three per word. Keep the word position with the best mean probability of the truth on two swaps, score the third; mean over the three rotations."""
    q, hit = q.reshape(-1, 3), hit.reshape(-1, 3); assert (word.reshape(-1, 3) == np.arange(len(q))[:, None]).all()
    return np.mean([hit[np.delete(q, k, 1).mean(1).argmax(), k] for k in range(3)])


if __name__ == "__main__":
    from src.twins import facts, whole
    from t1_pairs import load, tokenizer
    from t1_weak import DROP
    F, C = facts(); W, keep = whole(tokenizer()); rel = np.array([x["relation"] for x in F]); ok = keep & ~np.isin(rel, DROP); ids = np.where(ok)[0]; rng = np.random.default_rng(0)
    for a in sys.argv[1:]:
        R = {}
        for size in ("90M", "300M", "1B"):
            g = glob.glob(f"runs/N1_swap/*DataDecide-{a}-{size}@*default.npz")
            if not g: continue
            Z = np.load(g[0]); y = dict(zip(ids, load(g[0].replace("N1_swap", "T1_twins"), F, C, W, keep)[1][ok[keep]])); lp = Z["lp"]; fact = Z["fact"]; q = np.zeros(len(lp)); hit = np.zeros(len(lp), bool)
            for i, f in enumerate(fact): n = len(C[rel[f]]); v = np.where(W[rel[f]], lp[i, :n], -np.inf); t = C[rel[f]].index(F[f]["answer"]); q[i] = np.exp(v[t] - np.logaddexp.reduce(v)); hit[i] = v[t] == v.max()
            u, s = np.unique(fact, return_index=True); e = np.r_[s[1:], len(fact)]; R[size] = np.array([[y[f], cue(q[i:j], hit[i:j], Z["word"][i:j])] for f, i, j in zip(u, s, e)], float)
            print(f"{a:14s} {size:5s} n {len(u)} real name {R[size][:, 0].mean():.3f}  made-up name {R[size][:, 1].mean():.3f}  difference {np.subtract(*R[size].mean(0)):.3f} | of the right answers, kept with a made-up name {R[size][R[size][:, 0] == 1, 1].mean():.2f}")
        d = R["1B"] - R["90M"]; b = [(lambda m: m[1] / m[0])(d[rng.integers(0, len(d), len(d))].mean(0)) for _ in range(1000)]; print(f"{a:14s} gain {d[:, 0].mean():.3f}, of it with made-up names {d[:, 1].mean():.3f}: share {d[:, 1].mean() / d[:, 0].mean():.2f} [{np.quantile(b, .025):.2f} {np.quantile(b, .975):.2f}]")
        r = rel[u]; print("   by relation (gain, share):", {k: (round(d[r == k, 0].mean(), 2), round(d[r == k, 1].mean() / d[r == k, 0].mean(), 2)) for k in np.unique(r)})
