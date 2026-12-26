"""Exploratory, after D2's verdict (docs/21): is plain confidence all that a moved detector picks up? Changes no verdict.
Compares secret and other facts only within ten equal groups of the target's confidence.   python analysis/d2b_confidence.py runs/D2_secret smollm1.7b qwen1.5b"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import rankdata, spearmanr
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import d2_secret as D
from d1b_robustness import strat
D.SHUFFLES = 1


def run(a): D.SHUFFLES = 1; D.MAPS = ("ordinary",); return D.one_fold(a)[0]


def main(out, names):
    from src.whose_state import load_facts
    F = load_facts(); Z = json.load(open(f"{out}/facts.json")); ids, rest = np.array(Z["ids"]), np.array(Z["rest"]); Y = np.array(Z["member"], bool); X, C = {}, {}
    for m in names:
        for l in (0, 1): p = f"{out}/{m}_{l}_H.npy"; X[m, l] = (p, dict(task=ids, rest=rest, st=np.arange(len(F), np.load(p, mmap_mode="r").shape[1]))); C[m, l] = np.load(f"{out}/{m}_{l}.npz")["conf"][ids]
    S = np.array([F[i]["subject"] for i in ids]); fl = D.folds(S)
    with ProcessPoolExecutor(4) as ex: fo = list(ex.map(run, [(X, Y, f, names) for f in fl]))
    _, g = np.unique(S, return_inverse=True); n = g.max() + 1; rng = np.random.default_rng(4); K = ("own", "same_model", "other_model:ordinary")
    def T(w):
        r = {}
        for k in K:
            v = [(D.auc(Y[f["test"], b[1]], x, w[f["test"]]), strat(Y[f["test"], b[1]], x, w[f["test"]], np.ceil(rankdata(C[b][f["test"]]) / len(x) * 10)), spearmanr(x, -C[b][f["test"]])[0]) for o, f in zip(fo, fl) for (q, a, b), x in o.items() if q == k]
            r[k + " | plain"], r[k + " | at equal confidence"], r[k + " | rank correlation with low confidence"] = np.mean(v, 0)
        r["confidence left inside the groups"] = np.mean([strat(Y[f["test"], b[1]], -C[b][f["test"]], w[f["test"]], np.ceil(rankdata(C[b][f["test"]]) / len(f["test"]) * 10)) for f in fl for b in C]); return r
    pt = T(np.ones(len(g))); B = [T(np.bincount(rng.integers(0, n, n), minlength=n)[g].astype(float)) for _ in range(200)]; R = {k: [round(float(v), 3)] + np.round(np.percentile([b[k] for b in B], [2.5, 97.5]), 3).tolist() for k, v in pt.items()}
    for k, v in R.items(): print(k, v)
    json.dump(R, open(f"{out}/confidence.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2:])
