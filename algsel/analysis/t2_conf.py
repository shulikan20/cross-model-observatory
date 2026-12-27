"""T2, exploratory: is the rise with size only higher confidence? Repetition by a model from other data, within bands of the first model's confidence."""
import glob, re, sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np
from src.twins import OUT, facts, whole
from t1_pairs import load, tokenizer
from t1_weak import DROP
F, C = facts(); W, keep = whole(tokenizer()); rel = np.array([x["relation"] for x in F])[keep]; ok = ~np.isin(rel, DROP); ids = np.array([x["id"] for x in F])[keep][ok]; rel = rel[ok]; B = {tuple(l.split("\t")[:2]) for l in open("runs/T1_twins/bad.tsv")}; E = [0, .2, .35, .5, .65, .8, .9, 1.01]
print("confidence of A   ", *[f"{a:.2f}-{min(b, 1):.2f}" for a, b in zip(E, E[1:])], sep="  ")
for size in ("90M", "300M", "1B"):
    M = {}
    for f in sorted(glob.glob(f"{OUT}/allenai*-{size}@*.npz")): M[re.search(r"DataDecide-(.*)-\d+[MB]@", f)[1], f[-9:]] = [v[ok] for v in load(f, F, C, W, keep)]
    for kind in ("other data", "twin"):
        R = {k: [[] for _ in E[1:]] for k in ("wrong", "right", "acc")}
        for a, (pa, ya, ca, _) in M.items():
            bad = np.array([(str(i), C[q][p]) in B for i, q, p in zip(ids, rel, pa)])
            for b, (pb, *_) in M.items():
                if a == b or (a[0] == b[0]) != (kind == "twin"): continue
                for k, (x, y) in enumerate(zip(E, E[1:])): m = (ca >= x) & (ca < y); R["wrong"][k].append((pa == pb)[m & ~ya & ~bad]); R["right"][k].append((pa == pb)[m & ya]); R["acc"][k].append(ya[m & ~bad])
        if any(len(v) for v in R["wrong"][0]):
            for k, v in R.items():
                if k != "acc" or kind != "twin": print(f"{size:5s}{kind:11s}{dict(wrong='wrong repeated', right='right repeated', acc='A is right')[k]:15s}", *[f"{np.concatenate(x).mean():9.2f}" if len(np.concatenate(x)) > 30 else "        -" for x in v], sep="  ")
