"""S2, after the verdict: the share without help from the true answer, and a sample of the made-up names."""
import glob, sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np
from src.swap import swaps
from src.twins import facts, whole
from t1_pairs import tokenizer
from t1_weak import DROP
F, C = facts(); W, keep = whole(tokenizer()); rel = np.array([x["relation"] for x in F]); ids = np.where(keep & ~np.isin(rel, DROP))[0]
def pick(q, h):   # q, h: words x 3; choose the word on two swaps, score the third
    return np.mean([h[np.delete(q, k, 1).mean(1).argmax(), k] for k in range(3)])
def table(name):
    Z = np.load(glob.glob(f"runs/S2_swap/*{name}*npz")[0]); lp, fact, word = Z["lp"], Z["fact"], Z["word"]; u, s = np.unique(fact, return_index=True); T = []
    for f, i, j in zip(u, s, np.r_[s[1:], len(fact)]):
        n = len(C[rel[f]]); v = np.where(W[rel[f]], lp[i:j, :n], -np.inf); p = np.exp(v - np.logaddexp.reduce(v, 1)[:, None]); t = C[rel[f]].index(F[f]["answer"]); h = p[:, t] == p.max(1); w = word[i:j]; m = w >= 0; own = p[w == -2][0].argmax(); a = w == -1
        T.append([h[w == -2][0], pick(p[m, t].reshape(-1, 3), h[m].reshape(-1, 3)), pick(p[m, own].reshape(-1, 3), h[m].reshape(-1, 3)), h[m].mean(), h[a].mean(), np.mean([h[a][np.delete(np.arange(3), k)[np.delete(p[a, t], k).argmax()]] for k in range(3)])])
    return np.array(T, float)
S = {}
for a, (lo, hi) in {**{r: (f"DataDecide-{r}-90M@", f"DataDecide-{r}-1B@") for r in ("c4", "dolma1_7", "fineweb-edu")}, "pythia": ("pythia-160m.", "pythia-1.4b.")}.items():
    A, B = table(lo), table(hi); d = (B - A).mean(0); print(f"{a:12s} share of the gain: word chosen by truth {d[1] / d[0]:.2f} | by the model's own answer {d[2] / d[0]:.2f} | any word, no choice {d[3] / d[0]:.2f} | placebo, no choice {d[4] / d[0]:+.2f}, best of two by truth {d[5] / d[0]:+.2f}")
Z = dict(np.load(glob.glob("runs/S2_swap/*c4-1B*")[0])); R = swaps([F[i] for i in ids], seed=1, extra=True); assert len(R) == len(Z["lp"]); H = []
for i, (k, j, p) in enumerate(R):
    f = ids[k]; n = len(C[rel[f]]); v = np.where(W[rel[f]], Z["lp"][i, :n], -np.inf)
    if j >= 0 and C[rel[f]][v.argmax()] == F[f]["answer"]: H.append((F[f]["subject"], p, F[f]["answer"]))
print(len(H), "swaps still answered as before; sample:")
for i in np.random.default_rng(0).choice(len(H), 60, replace=False): print("  ", H[i][0], "->", H[i][1], "|", H[i][2])
