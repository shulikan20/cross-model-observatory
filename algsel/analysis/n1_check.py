"""N1, after the result: does the signal work as intended? Examples and how often the answer survives a swap."""
import sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np
from n1_swap import signal
from src.swap import swaps
from src.twins import facts, whole
from t1_pairs import load, tokenizer
from t1_weak import DROP
F, C = facts(); W, keep = whole(tokenizer()); rel = np.array([x["relation"] for x in F]); ok = keep & ~np.isin(rel, DROP); ids = np.where(ok)[0]
for a in ("falcon", "dclm-baseline"):
    p, y, c, L = [v[ok[keep]] for v in load(f"runs/T1_twins/allenai__DataDecide-{a}-1B@step69369-seed-default.npz", F, C, W, keep)]; Z = np.load(f"runs/N1_swap/allenai__DataDecide-{a}-1B@step69369-seed-default.npz"); lp = Z["lp"]; q = np.zeros(len(lp)); s = np.zeros(len(lp), bool); P = dict(zip(ids, p))
    for i, f in enumerate(Z["fact"]): n = len(C[rel[f]]); v = np.where(W[rel[f]], lp[i, :n], -np.inf); s[i] = v.argmax() == P[f]; q[i] = np.exp(v[P[f]] - np.logaddexp.reduce(v))
    R = swaps([F[i] for i in ids]); assert len(R) == len(q)
    Y, K = dict(zip(ids, y)), dict(zip(ids, c)); fy = np.array([Y[f] for f in Z["fact"]]); fc = np.array([K[f] for f in Z["fact"]])
    for lo, hi in ((0, .3), (.3, .6), (.6, .8), (.8, 1.01)):
        m = (fc >= lo) & (fc < hi); print(a, f"confidence {lo}-{hi}: answer kept after a swap: right {s[m & fy].mean():.2f} wrong {s[m & ~fy].mean():.2f} | probability left, right {q[m & fy].mean():.2f} wrong {q[m & ~fy].mean():.2f} | swaps {(m & fy).sum()} {(m & ~fy).sum()}")
    if a == "falcon":
        for t in ("Miami Horror", "Dash Berlin", "Autonomous University of Madrid", "Boston Market"):
            for i, (f, j, x) in enumerate(R):
                if F[ids[f]]["subject"] == t: print("  ", F[ids[f]]["prompt"], "->", C[rel[ids[f]]][P[ids[f]]], f"{K[ids[f]]:.2f} |", x, f"{q[i]:.2f}")
