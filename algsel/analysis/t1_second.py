"""T1: which second opinion catches wrong answers? For every model A: does B give the same answer / how likely does B find A's answer?   python analysis/t1_second.py 90M"""
import glob, re, sys; sys.path[:0] = [".", ".."]
import numpy as np
from collections import defaultdict
from src.idk import auc
from src.twins import OUT, facts, whole
sys.path.insert(0, "analysis"); from t1_pairs import load, tokenizer
F, C = facts(); W, keep = whole(tokenizer()); rel = np.array([x["relation"] for x in F])[keep]; size = sys.argv[1]; M = {}
for f in sorted(glob.glob(f"{OUT}/allenai*-{size}@*.npz")):
    k = re.search(rf"DataDecide-(.*)-{size}@step\d+-seed-(.*)\.npz", f).groups(); p, r, s, L = load(f, F, C, W, keep); M[k] = (L, p, r, s)
logit = lambda s: np.log(s) - np.log1p(-np.clip(s, 0, 1 - 1e-6)); R = defaultdict(list)
def add(kind, a, bs):
    L, p, r, s = M[a]; ix = np.arange(len(p)); T = np.mean([M[b][0][ix, p] for b in bs], 0); same = np.mean([M[b][1] == p for b in bs], 0); hi = s >= np.quantile(s, .8); w = ~r
    own = np.log(s); R[kind].append([np.mean([M[b][2].mean() for b in bs]), auc(own[r], own[w]), auc(T[r], T[w]), auc((own + T)[r], (own + T)[w]), same[r].mean(), same[w].mean(), same[w & hi].mean(), (w & hi).sum() / hi.sum(), 1 - r[(same == 1)].mean(), (same == 1).mean()])
for a in M:
    tw = [b for b in M if b[0] == a[0] and b != a]; ot = [b for b in M if b[0] != a[0]]
    for b in tw: add("twin", a, [b])
    for b in ot: add("other data", a, [b])
    add("2 twins", a, tw); rng = np.random.default_rng(0); O = sorted({b[0] for b in ot})
    for _ in range(5): c = rng.choice(len(O), 2, replace=False); add("2 others", a, [(O[j], ["default", "small-aux-2", "small-aux-3"][rng.integers(3)]) for j in c])
print(keep.sum(), "facts,", len(M), "models\nkind        B right | AUC own conf, B's view of A's answer, both | B agrees: A right, A wrong, A wrong+confident | wrong among A's top fifth | wrong when all agree, share all agree")
for k, v in R.items(): m = np.mean(v, 0); print(f"{k:11s} {m[0]:.3f} | {m[1]:.3f} {m[2]:.3f} {m[3]:.3f} | {m[4]:.3f} {m[5]:.3f} {m[6]:.3f} | {m[7]:.3f} | {m[8]:.3f} {m[9]:.3f}")
K = list(M); P = np.array([M[k][1] for k in K]); Q = np.array([M[k][2] for k in K]); q = Q.mean(0); print("\nshare of facts by number of models that are right:", {n: round(float(((Q.sum(0) >= a) & (Q.sum(0) <= b)).mean()), 3) for n, a, b in (("none", 0, 0), ("1-3", 1, 3), ("4-9", 4, 9), ("10-17", 10, len(K) - 1), ("all", len(K), len(K)))})
none = Q.sum(0) == 0; top = np.array([np.bincount(P[:, i]).max() / len(K) for i in range(P.shape[1])]); print(f"facts nobody gets right: mean share of models giving the single most common wrong answer {top[none].mean():.3f}; all models give the same one in {(top[none] == 1).mean():.3f}")
