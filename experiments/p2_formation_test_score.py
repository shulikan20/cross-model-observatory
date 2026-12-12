"""Score the confirmatory formation run (H-018, pre-registered FINDINGS 2026-12-12 18:12 UTC).

Written before the test run exists. Uses p2_formation_analysis.analyse unchanged for P1-P3, and for P4 a
probe trained on train-split matched full-stage entity states from the train+val cache, applied to test.

    python3 -m experiments.p2_formation_test_score
Output: runs/p2-formation-test/score.json
"""
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression

import experiments.p2_formation_analysis as A

ROOT = A.ROOT
TV_RUN, TV_CACHE = os.path.join(ROOT, "runs", "p2-formation"), os.path.join(ROOT, "cache", "p2-formation")
TE_RUN, TE_CACHE = os.path.join(ROOT, "runs", "p2-formation-test"), os.path.join(ROOT, "cache", "p2-formation-test")
MODELS = ["qwen0.5b", "qwen1.5b", "qwen3b", "smollm1.7b", "olmo1b"]


def full_states(run, cache, model, layer, split):
    W = json.load(open(os.path.join(run, "worlds.json")))["worlds"]
    Z = np.load(os.path.join(cache, f"{model}.npz"))
    X, y, match = [], [], []
    for k, (wi, oi, st) in enumerate(Z["jobs"]):
        w = W[wi]
        if st == 3 and w["split"] == split:
            X.append(Z["H_ent"][k, layer].astype(np.float64)); y.append(int(w["flipped"])); match.append(bool(w["match"]))
    return np.array(X), np.array(y), np.array(match)


def main():
    W = json.load(open(os.path.join(TE_RUN, "worlds.json")))
    rng = np.random.default_rng(0)
    A.RUN, A.CACHE = TE_RUN, TE_CACHE
    out = {}
    for m in MODELS:
        r, _ = A.analyse(m, W["worlds"], W["orders"], rng)
        L = r["L"]
        l = int(round(0.75 * L))
        Xtr, ytr, mtr = full_states(TV_RUN, TV_CACHE, m, l, "train")
        Xtr, ytr = Xtr[mtr], ytr[mtr]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        clf = LogisticRegression(C=0.1, max_iter=2000).fit((Xtr - mu) / sd, ytr)
        Xte, yte, mte = full_states(TE_RUN, TE_CACHE, m, l, "test")
        acc_m = float(clf.score((Xte[mte] - mu) / sd, yte[mte]))
        acc_mm = float(clf.score((Xte[~mte] - mu) / sd, yte[~mte]))
        matched = r["margin"]["match|ERU"][0]
        out[m] = dict(application_index=r["application_index"], association=r["association"],
                      matched=r["margin"]["match|ERU"], ratio=r["association"][0] / matched if matched else None,
                      probe_layer=l, probe_match=acc_m, probe_mismatch=acc_mm, probe_gap=acc_m - acc_mm)
        print(m, json.dumps(out[m]))
    ai = {m: out[m]["application_index"] for m in MODELS}
    P1 = all(ai[m][1] > 0 for m in ["qwen1.5b", "qwen3b", "smollm1.7b"])
    P2_fail = [m for m in MODELS if out[m]["ratio"] is None or out[m]["ratio"] < 0.6]
    P3 = ai["qwen0.5b"][0] < ai["qwen1.5b"][0] < ai["qwen3b"][0] and ai["qwen3b"][1] > ai["qwen0.5b"][0]
    P4 = out["qwen3b"]["probe_gap"] >= 0.10 and out["qwen0.5b"]["probe_gap"] < 0.10
    verdict = "refuted" if (not P3 or len(P2_fail) >= 2) else ("confirmed_heldout" if (P1 and not P2_fail and P4) else "weakened")
    score = dict(P1=P1, P2=not P2_fail, P2_fail=P2_fail, P3=P3, P4=P4, verdict=verdict)
    print(json.dumps(score))
    json.dump(dict(models=out, score=score), open(os.path.join(TE_RUN, "score.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
