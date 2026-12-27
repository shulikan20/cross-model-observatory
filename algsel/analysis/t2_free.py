"""T2, robustness (exploratory): the same with free answers, that is, the most likely word of the whole vocabulary."""
import glob, sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np
from src.twins import OUT, facts, whole
from t1_pairs import load, tokenizer
from t1_weak import DROP
F, C = facts(); tok = tokenizer(); W, keep = whole(tok); rel = np.array([x["relation"] for x in F])[keep]; ok = ~np.isin(rel, DROP); G = [x for x, k in zip([x for x, k in zip(F, keep) if k], ok) if k]; ids = np.array([x["id"] for x in G]); B = {tuple(l.split("\t")[:2]) for l in open("runs/T1_twins/bad.tsv")}
key = np.array([tok(" " + x["answer"], add_special_tokens=False)["input_ids"][0] for x in G])
for size in ("90M", "1B"):
    M = {}
    for r in sys.argv[1:]:
        for f in sorted(glob.glob(f"{OUT}/allenai__DataDecide-{r}-{size}@*.npz")): p, y, c, _ = [v[ok] for v in load(f, F, C, W, keep)]; Z = np.load(f); M[r, f[-12:]] = (Z["top"][keep][ok], p, y, np.exp(Z["lp"][keep][ok].max(1)))
    for top in (.2, .1, .05):
        T = {"twin": [], "other data": []}; n = []
        for a, (ta, pa, ya, ca) in M.items():
            listed = np.array([tok.decode([t]) == " " + C[x["relation"]][p] for t, p, x in zip(ta, pa, G)]); bad = np.array([(str(i), C[x["relation"]][p]) in B for i, p, x in zip(ids, pa, G)]); m = listed & (ta != key) & ~bad & (ca >= np.quantile(ca, 1 - top)); n.append(m.sum())   # sure in absolute terms: probability among all words
            for b, (tb, *_) in M.items():
                if a != b: T["twin" if a[0] == b[0] else "other data"].append((ta == tb)[m].mean())
        print(size, f"most confident {top:.0%} by absolute probability: {np.mean(n):.0f} wrong per model; free answer repeated by", {k: round(float(np.mean(v)), 3) for k, v in T.items()})
