"""Score R1-X-1b (FINDINGS 2026-12-16 pre-registration). Primary: task-mean AUC; E_auc = (AUC - .5)/(AUC_Bgt - .5).
Bootstrap (2000) over test items within tasks, paired across conditions; random-init pooled resamples seeds too.

    python3 experiments/r1x_chen2_score.py runs/r1x-chen-gpt2
"""
import json, os, sys
import numpy as np

NB = 2000


def fast_auc(y, s):
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r); r = (sums / cnt)[inv]
    npos = y.sum(); nneg = len(y) - npos
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def main(run):
    res = json.load(open(os.path.join(run, "results.json")))
    P = res["probe"]; rng = np.random.default_rng(0)
    conds = ["A", "Bgt", "trained", "emb", "rand1", "rand2", "rand3", "gshuf"]
    point = {c: np.mean([fast_auc(np.array(P[t]["y"]), np.array(P[t][f"dec:{c}"])) for t in P]) for c in conds}
    boot = {c: np.zeros(NB) for c in conds}
    for t in P:
        y = np.array(P[t]["y"]); n = len(y)
        D = {c: np.array(P[t][f"dec:{c}"]) for c in conds}
        for b in range(NB):
            ix = rng.integers(0, n, n)
            if y[ix].min() == y[ix].max():
                ix = np.arange(n)
            for c in conds:
                boot[c][b] += fast_auc(y[ix], D[c][ix]) / len(P)
    E = lambda a: (a - 0.5) / (boot["Bgt"] - 0.5)  # noqa: E731
    Ep = lambda c: (point[c] - 0.5) / (point["Bgt"] - 0.5)  # noqa: E731
    Et = E(boot["trained"])
    seeds = ["rand1", "rand2", "rand3"]
    Er = np.stack([E(boot[s]) for s in seeds]); pick = rng.integers(0, 3, (NB, 3))
    Erp = Er[pick, np.arange(NB)[:, None]].mean(1)
    fl = {"rand_pooled": (float(np.mean([Ep(s) for s in seeds])), Erp), "emb": (Ep("emb"), E(boot["emb"])),
          "gshuf": (Ep("gshuf"), E(boot["gshuf"]))}
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
    out = {"auc": {c: float(point[c]) for c in conds}, "E_trained": {"mean": Ep("trained"), "ci": ci(Et)},
           "reproduced": bool(point["trained"] >= point["Bgt"] - 0.03), "ce": res["ce"], "floors": {}}
    for f, (m, d) in fl.items():
        out["floors"][f] = {"E": m, "ci": ci(d), "ratio": m / Ep("trained"), "diff_ci": ci(Et - d)}
    r = {f: out["floors"][f]["ratio"] for f in fl}
    out["predictions"] = {"P1_emb_ge_0.8": r["emb"] >= 0.8, "P1_killed_emb_lt_0.6": r["emb"] < 0.6,
                          "P2_rand_le_0.5": r["rand_pooled"] <= 0.5, "P2_killed_rand_gt_0.7": r["rand_pooled"] > 0.7,
                          "P3_gshuf_le_0.1": r["gshuf"] <= 0.1, "P3_killed_gshuf_gt_0.3": r["gshuf"] > 0.3}
    out["learned_but_lexical_confirmed"] = bool(out["predictions"]["P1_emb_ge_0.8"] and out["predictions"]["P2_rand_le_0.5"])
    acc = {c: float(np.mean([np.mean(P[t][c]) for t in P])) for c in conds}
    out["accuracy_secondary"] = acc
    json.dump(out, open(os.path.join(run, "score.json"), "w"), indent=1, default=lambda o: o.item())
    print(json.dumps(out, indent=1, default=lambda o: o.item()))


if __name__ == "__main__":
    main(sys.argv[1])
