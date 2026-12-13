"""G3 diagnostic (exploratory; definition introduced AFTER seeing the explore results, see FINDINGS): leave-TWO-relations-out
'2 vs 2' test, whose chance is exactly 0.5 whatever the hubness of seen targets. For each unordered pair of relations
(r1, r2): fit the ridge map on the other 6 relations (fit pairs), predict both held-out relations for each unseen-object
test pair; correct if cos(p1,t1) + cos(p2,t2) > cos(p1,t2) + cos(p2,t1). Mean over the 28 relation pairs and test pairs.
Why: leave-one-relation-out retrieval among 8 candidates is biased below 1/8 (predictions fall near the 7 fitted targets).
Centring: per fold, each pair's vectors are centred on the KEPT relations only. (A first version centred on all 8, which
leaks the held-out pair's sum into the fit: every source/target, random ones included, then scored 0.7-0.93.)

    python3 -m experiments.p2_relations_2v2 --split explore
"""
import argparse, itertools, json, os
import numpy as np
from experiments.p2_relations import (PAIR_RELS, LMS, load_feats, ridge, scene_table, stimuli)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def raw(T, pairs):
    return np.stack([np.stack([T[p][r] for r in PAIR_RELS]) for p in pairs]).astype(np.float64)


def two_v_two(a_s, b_s, a_d, b_d):
    nR = a_s.shape[1]; out = []
    for r1, r2 in itertools.combinations(range(nR), 2):
        keep = [q for q in range(nR) if q not in (r1, r2)]
        c = lambda A: A - A[:, keep].mean(1, keepdims=True)
        a_s_, b_s_, a_d_, b_d_ = c(a_s), c(b_s), c(a_d), c(b_d)
        M = ridge(a_s_[:, keep].reshape(-1, a_s_.shape[-1]), a_d_[:, keep].reshape(-1, a_d_.shape[-1]))
        p1, p2 = M(b_s_[:, r1]), M(b_s_[:, r2]); t1, t2 = b_d_[:, r1], b_d_[:, r2]
        cos = lambda x, y: np.sum(x * y, 1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1) + 1e-12)
        out.append(np.mean(cos(p1, t1) + cos(p2, t2) > cos(p1, t2) + cos(p2, t1)))
    return float(np.mean(out))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="explore"); a = ap.parse_args()
    S = stimuli(); F = load_feats(S, print)
    pf = sorted({s["pair"] for s in S if s["split"] == "fit" and s["y"] != "jar"})
    pt = sorted({s["pair"] for s in S if s["split"] == a.split and s["y"] != "jar"})
    R = {k: (raw(scene_table(S, X), pf), raw(scene_table(S, X), pt)) for k, X in F.items()}
    res = {}
    for v in [k for k in F if k not in LMS]:
        for m in LMS:
            for d, (s_, t_) in (("v2l", (v, m)), ("l2v", (m, v))):
                res[f"{v}~{m}|{d}"] = two_v_two(R[s_][0], R[s_][1], R[t_][0], R[t_][1])
                print(f"{v:16s} {m:14s} {d} {res[f'{v}~{m}|{d}']:.3f}", flush=True)
    json.dump(res, open(os.path.join(ROOT, "runs", "p2-relations", f"results_2v2_{a.split}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
