"""N1: does the need for the whole name tell shared knowledge from shared guesses?   python analysis/n1_swap.py [size] recipe ..."""
import glob, re, sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np


def signal(lp, fact, word, pick, own):
    """Own log-probability of the picked answer minus its best mean over swaps of one word."""
    S = {}
    for f in np.unique(fact):
        m = fact == f; v = lp[m, pick[f]]; w = word[m]; S[f] = own[f] - max(v[w == k].mean() for k in np.unique(w))
    return S


if __name__ == "__main__":
    from c1_consensus import auc_pairs
    from src.twins import OUT, facts, whole
    from t1_pairs import load, tokenizer
    from t1_weak import DROP, cv
    F, C = facts(); W, keep = whole(tokenizer()); rel = np.array([x["relation"] for x in F]); ok = keep & ~np.isin(rel, DROP); ids = np.where(ok)[0]; sub = ok[keep]; r = np.unique(rel[ok], return_inverse=True)[1]; B = {tuple(l.split("\t")[:2]) for l in open("runs/T1_twins/bad.tsv")}
    M = {}
    for f in sorted(glob.glob(f"{OUT}/allenai*-1B@*.npz")): M[re.search(r"DataDecide-(.*)-1B@", f)[1], f[-9:]] = [v[sub] for v in load(f, F, C, W, keep)]
    for a in sys.argv[1:]:
        p, y, c, L = M[a, "fault.npz"]; Z = np.load(glob.glob(f"runs/N1_swap/*DataDecide-{a}-1B@*default.npz")[0]); lp = Z["lp"].copy()
        for i, f in enumerate(Z["fact"]): n = len(C[rel[f]]); v = np.where(W[rel[f]], lp[i, :n], -np.inf); lp[i, :n] = v - np.logaddexp.reduce(v)
        S = signal(lp, Z["fact"], Z["word"], dict(zip(ids, p)), dict(zip(ids, np.log(c)))); s = np.array([S.get(i, np.nan) for i in ids]); share = np.mean([M[b][0] == p for b in M if b[0] != a], 0); bad = np.array([(str(F[i]["id"]), C[rel[i]][q]) in B for i, q in zip(ids, p)])
        for name, m in (("all facts", share >= 0), ("models agree (60%)", share >= .6), ("all others agree", share == 1)):
            m = m & ~bad; one = np.isnan(s[m]).mean(); m &= ~np.isnan(s); n0 = 0 * r[m]; q = lambda v, g=n0: (lambda t: t[0] / t[1])(auc_pairs(v, y[m], g)); lc = np.log(c[m] / (1 - c[m] + 1e-6)); G = []
            for seed in range(10): fold = np.random.default_rng(seed).integers(0, 5, m.sum()); G.append([q(cv(np.c_[lc, s[m]][:, :k], y[m], fold)[0]) for k in (1, 2)])
            g = np.mean(G, 0); print(f"{a:14s} {name:19s} n {m.sum()} (one-word {one:.2f}) wrong {(~y[m]).sum()} | confidence {q(c[m]):.3f} signal {q(s[m]):.3f} | within relation: {q(c[m], r[m]):.3f} {q(s[m], r[m]):.3f} | held out: confidence {g[0]:.3f}, both {g[1]:.3f}, gain {g[1] - g[0]:+.3f}")
