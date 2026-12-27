"""S1, exploratory: is the made-up-name gain only a rare kept word that still identifies the entity? Split by the rarest word, and compare with the same word in other real entities."""
import glob, sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np
from wordfreq import zipf_frequency as z
from s1_split import cue
from src.twins import facts, whole
from t1_pairs import load, tokenizer
from t1_weak import DROP
F, C = facts(); W, keep = whole(tokenizer()); rel = np.array([x["relation"] for x in F]); ok = keep & ~np.isin(rel, DROP); ids = np.where(ok)[0]
for a in sys.argv[1:]:
    R = {}
    for size in ("90M", "1B"):
        g = glob.glob(f"runs/N1_swap/*DataDecide-{a}-{size}@*default.npz")[0]; Z = np.load(g); y = dict(zip(ids, load(g.replace("N1_swap", "T1_twins"), F, C, W, keep)[1][ok[keep]])); lp = Z["lp"]; fact = Z["fact"]; q = np.zeros(len(lp)); hit = np.zeros(len(lp), bool)
        for i, f in enumerate(fact): n = len(C[rel[f]]); v = np.where(W[rel[f]], lp[i, :n], -np.inf); t = C[rel[f]].index(F[f]["answer"]); q[i] = np.exp(v[t] - np.logaddexp.reduce(v)); hit[i] = v[t] == v.max()
        u, s = np.unique(fact, return_index=True); e = np.r_[s[1:], len(fact)]; R[size] = np.array([[y[f], cue(q[i:j], hit[i:j], Z["word"][i:j])] for f, i, j in zip(u, s, e)], float)
    rare = np.array([min(z(w, "en") for w in F[f]["subject"].split()) for f in u]); has = np.array([F[f]["answer"].lower() in F[f]["subject"].lower() for f in u]); two = np.array([len(F[f]["subject"].split()) == 2 for f in u]); d = R["1B"] - R["90M"]
    for name, m in [(f"rarest word {lo}-{hi}", (rare >= lo) & (rare < hi)) for lo, hi in ((0, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 9))] + [("answer inside the name", has), ("answer not in the name", ~has), ("two words", two), ("three or more", ~two)]:
        print(f"{a:14s} {name:24s} n {m.sum():4d} real 90M {R['90M'][m, 0].mean():.2f} 1B {R['1B'][m, 0].mean():.2f} | made-up {R['90M'][m, 1].mean():.2f} {R['1B'][m, 1].mean():.2f} | share of gain {d[m, 1].mean() / d[m, 0].mean():.2f}")
