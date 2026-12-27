"""S2 (docs/42_protocol_S2.md): verdict.   python analysis/s2_verdict.py"""
import glob, sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np
from wordfreq import zipf_frequency as z
from s1_split import cue
from src.twins import facts, whole
from t1_pairs import tokenizer
PAIRS = {a: (f"DataDecide-{a}-90M@", f"DataDecide-{a}-1B@") for a in ("c4", "dolma1_7", "fineweb-edu")} | {"pythia": ("pythia-160m.", "pythia-1.4b.")}
F, C = facts(); W, keep = whole(tokenizer()); rel = np.array([x["relation"] for x in F]); rng = np.random.default_rng(0)


def table(name):
    """One row per fact: real name right, one word swapped, all words swapped."""
    Z = np.load(glob.glob(f"runs/S2_swap/*{name}*npz")[0]); lp, fact, word = Z["lp"], Z["fact"], Z["word"]; q = np.zeros(len(lp)); hit = np.zeros(len(lp), bool)
    for i, f in enumerate(fact): n = len(C[rel[f]]); v = np.where(W[rel[f]], lp[i, :n], -np.inf); t = C[rel[f]].index(F[f]["answer"]); q[i] = np.exp(v[t] - np.logaddexp.reduce(v)); hit[i] = v[t] == v.max()
    u, s = np.unique(fact, return_index=True); e = np.r_[s[1:], len(fact)]; T = []
    for i, j in zip(s, e): m = word[i:j] >= 0; T.append([hit[i:j][word[i:j] == -2][0], cue(q[i:j][m], hit[i:j][m], word[i:j][m]), hit[i:j][word[i:j] == -1].mean()])
    return u, np.array(T, float)


ok = {}; common = []
for a, (lo, hi) in PAIRS.items():
    u, A = table(lo); v, B = table(hi); assert (u == v).all(); d = B - A; share = lambda x, k=1: x[:, k].mean() / x[:, 0].mean(); b = [d[rng.integers(0, len(d), len(d))] for _ in range(1000)]; ci = np.quantile([share(x) for x in b], [.025, .975]); cp = np.quantile([share(x, 2) for x in b], [.025, .975]); m = np.array([min(z(w, "en") for w in F[f]["subject"].split()) >= 3.5 for f in u])
    print(f"{a:12s} n {len(u)} | real {A[:, 0].mean():.3f} {B[:, 0].mean():.3f} | one word swapped {A[:, 1].mean():.3f} {B[:, 1].mean():.3f} | all swapped {A[:, 2].mean():.3f} {B[:, 2].mean():.3f} | share {share(d):.2f} [{ci[0]:.2f} {ci[1]:.2f}], placebo {share(d, 2):.2f} [{cp[0]:.2f} {cp[1]:.2f}], common words (n {m.sum()}) {share(d[m]):.2f} | right answers kept {B[B[:, 0] == 1, 1].mean():.2f}")
    if a == "pythia": ok["4 second family"] = share(d) >= .5
    else: ok["1 " + a] = ci[0] > .5; ok["2 " + a] = share(d, 2) <= .15; common.append(share(d[m]))
ok["3 common words"] = np.mean(common) >= .4; print("common words, mean", round(np.mean(common), 3)); print({k: bool(v) for k, v in ok.items()}, "CONFIRMED" if all(ok.values()) else "NOT CONFIRMED")
