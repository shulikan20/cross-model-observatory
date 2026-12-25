"""Exploratory, after D1's verdict (docs/19): how much does it depend on differences between kinds of facts? Changes no verdict.
    python analysis/d1b_robustness.py runs/D1_whose"""
import itertools, json, os, sys
import numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import d1_whose_state as D
from src.whose_state import load_facts


def strat(y, s, w, rel):
    """AUC over (right, wrong) pairs of the same relation, all such pairs weighted equally."""
    num = den = 0
    for r in np.unique(rel):
        m = rel == r; d = (w[m] * y[m]).sum() * (w[m] * ~y[m]).sum()
        if d > 0: num += d * D.auc(y[m], s[m], w[m]); den += d
    return num / den


def main(out):
    F = load_facts(); names = ("qwen1.5b", "qwen3b", "smollm1.7b", "olmo1b"); Z = {n: dict(np.load(f"{out}/{n}.npz")) for n in names}; depth = json.load(open(f"{out}/result.json"))["depth"]
    sp, su, rel = (np.array([f[k] for f in F]) for k in ("split", "subject", "relation")); S = np.random.default_rng(0).permutation(np.unique(su[sp == "train"])); half = np.isin(su, S[:len(S) // 2])
    ix = dict(map=np.where((sp == "train") & half)[0], det=np.where((sp == "train") & ~half)[0], val=np.where(sp == "val")[0], test=np.where(sp == "test")[0]); t = ix["test"]; P = {}
    for a, b in itertools.permutations(names, 2):
        o, _ = D.pair(Z[a]["H"][depth[a]], Z[b]["H"][depth[a]], Z[a]["right"], Z[b]["right"], ix, rel, k=5); o["confidence"] = Z[b]["conf"][t]; P[a, b] = (o, Z[a]["right"][t], Z[b]["right"][t])
    ks = ("moved", "own", "confidence", "reverse", "shared"); rt = rel[t]
    def T(ps, w):
        r = {}
        for k in ks:
            r["pooled_" + k] = np.mean([D.auc(b[a != b], o[k][a != b], w[a != b]) for o, a, b in ps]); r["within_" + k] = np.mean([strat(b[a != b], o[k][a != b], w[a != b], rt[a != b]) for o, a, b in ps]); r["all_" + k] = np.mean([D.auc(b, o[k], w) for o, a, b in ps])
        for h in ("pooled", "within"): r[h + "_share"] = (r[h + "_moved"] - .5) / (r[h + "_own"] - .5); r[h + "_moved_minus_confidence"] = r[h + "_moved"] - r[h + "_confidence"]; r[h + "_own_minus_confidence"] = r[h + "_own"] - r[h + "_confidence"]
        r["within_gain"] = r["within_moved"] - np.mean([strat(b[a != b], x[a != b], w[a != b], rt[a != b]) for o, a, b in ps for x in o["moved_swap"][:2]]); return r
    _, g = np.unique(su[t], return_inverse=True); n = g.max() + 1; rng = np.random.default_rng(2); ps = list(P.values()); pt = T(ps, np.ones(len(t)))
    B = [T(ps, np.bincount(rng.integers(0, n, n), minlength=n)[g].astype(float)) for _ in range(300)]; R = {k: [round(float(v), 3)] + np.round(np.percentile([b[k] for b in B], [2.5, 97.5]), 3).tolist() for k, v in pt.items()}
    R["bootstraps_with_pooled_share_below_quarter"] = float(np.mean([b["pooled_share"] < .25 for b in B])); R["within_share_by_pair"] = {f"{a}>{b}": round(float(T([p], np.ones(len(t)))["within_share"]), 2) for (a, b), p in P.items()}
    for k, v in R.items(): print(k, v)
    json.dump(R, open(f"{out}/robustness.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1])
