"""S3 (docs/44_question_S3.md).   python analysis/s3_verdict.py [names]"""
import glob, sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np
from s1_split import cue
from src.invent import invent
from src.twins import facts, whole
from t1_pairs import tokenizer
from t1_weak import DROP
F, C = facts(); W, keep = whole(tokenizer()); rel = np.array([x["relation"] for x in F]); ids = np.where(keep & ~np.isin(rel, DROP))[0]; R, other = invent([F[i] for i in ids]); G = np.array([ids[i] for i, *_ in R]); use = ~np.isin(rel[G], ["P176", "P178"])
if "names" in sys.argv:
    print(use.sum() // 7, "facts;", dict(zip(*np.unique(rel[G[::7][use[::7]]], return_counts=True))))
    for i in np.random.default_rng(1).choice(np.where(use)[0], 40, replace=False): print(R[i][1], F[G[i]]["subject"], "->", R[i][2], "|", F[G[i]]["answer"], "|", other[i])
    sys.exit()


def probs(Z):
    lp = Z["lp"]; P = np.zeros(lp.shape)
    for r in np.unique(rel[Z["fact"]]): m = rel[Z["fact"]] == r; n = len(C[r]); v = np.where(W[r], lp[m, :n], -np.inf); P[np.ix_(np.where(m)[0], np.arange(n))] = np.exp(v - np.logaddexp.reduce(v, 1)[:, None])
    return P


def table(name):
    """Per fact: real, invented same answer, invented other answer (truth), the same scored for the donors' answer, one word swapped (S2)."""
    Z = dict(np.load(glob.glob(f"runs/S3_invent/*{name}*npz")[0])); assert (Z["fact"] == G).all() and (Z["word"] == [k for _, k, _ in R]).all(); P = probs(Z); t = np.array([C[rel[f]].index(F[f]["answer"]) for f in G]); b = np.array([C[rel[f]].index(o) for f, o in zip(G, other)]); n = np.arange(len(G)); best = P.max(1); h = P[n, t] == best; g = P[n, b] == best
    Y = dict(np.load(glob.glob(f"runs/S2_swap/*{name}*npz")[0])); Q = probs(Y); ty = np.array([C[rel[f]].index(F[f]["answer"]) for f in Y["fact"]]); q = Q[np.arange(len(Q)), ty]; hy = q == Q.max(1); T = []
    for i in np.where(use)[0][::7]: m = (Y["fact"] == G[i]) & (Y["word"] >= 0); T.append([h[i + 6], h[i:i + 3].mean(), h[i + 3:i + 6].mean(), g[i + 3:i + 6].mean(), cue(q[m], hy[m], Y["word"][m])])
    return np.array(T, float)


S = []; rng = np.random.default_rng(0)
for a, (lo, hi) in {**{r: (f"DataDecide-{r}-90M@", f"DataDecide-{r}-1B@") for r in ("c4", "dolma1_7", "fineweb-edu")}, "pythia": ("pythia-160m.", "pythia-1.4b.")}.items():
    A, B = table(lo), table(hi); d = B - A; f = lambda x: x.mean(0)[1:] / x.mean(0)[0]; ci = np.quantile([f(d[rng.integers(0, len(d), len(d))])[0] for _ in range(1000)], [.025, .975]); s = f(d); S.append(s[0])
    print(f"{a:12s} n {len(d)} | real {A[:, 0].mean():.3f} {B[:, 0].mean():.3f} | invented {A[:, 1].mean():.3f} {B[:, 1].mean():.3f} | one word swapped {A[:, 4].mean():.3f} {B[:, 4].mean():.3f} | invented, other answer: truth {A[:, 2].mean():.3f} {B[:, 2].mean():.3f}, donors' answer {A[:, 3].mean():.3f} {B[:, 3].mean():.3f} | share {s[0]:.2f} [{ci[0]:.2f} {ci[1]:.2f}], one word swapped {s[3]:.2f}, other answer {s[1]:+.2f}")
m = np.mean(S); print("mean share", round(m, 3), "->", "recognition; claim about guessing dropped" if m < .2 else "cue is a large part" if m >= .35 else "both, open")
