"""E2 (D-049; FINDINGS 2026-12-16 pre-registration): token-identity donors vs random-init and trained donors.
Same statistic and selection as H-085 (experiments/p2_h085_score.py): replacement contrast, layer pair chosen per
(rule, donor, recipient) on the val run, read once on the test run. Trained/random cells come from the H-085 runs,
token-identity ('emb:<model>') cells from the E2 runs (same pairs, same recipients, same maps for each donor).

    python3 experiments/p2_h085e2_score.py
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.p2_randdonor_xval_score import cells

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = dict(val=["runs/p2-h085-val", "runs/p2-h085e2-val"], test=["runs/p2-h085-test", "runs/p2-h085e2-test"])


def kind(A):
    if A.startswith("emb:rand"):
        return "emb-random"
    if A.startswith("emb:"):
        return "emb-trained"
    return "random" if A.startswith("rand") else "trained"


def read(group):
    V, T = {}, {}
    for r in RUNS["val"]:
        V.update(cells(os.path.join(ROOT, r), "rep", group))
    for r in RUNS["test"]:
        T.update(cells(os.path.join(ROOT, r), "rep", group))
    out = {}
    for key, lv in V.items():
        if key in T:
            lay = max(lv, key=lv.get)
            if lay in T[key]:
                out[key] = T[key][lay]
    med = {k: float(np.median([v for key, v in out.items() if kind(key[1]) == k]))
           if any(kind(key[1]) == k for key in out) else float("nan")
           for k in ("trained", "random", "emb-trained", "emb-random")}
    n = {k: sum(kind(key[1]) == k for key in out) for k in med}
    t = med["trained"]
    ratio = {k: (med[k] / t if t > 0.05 else float("nan")) for k in med}
    return dict(median=med, n_cells=n, ratio_to_trained=ratio)


def main():
    res = {g: read(g) for g in ("diffw", "restw", "both")}
    d = res["diffw"]["ratio_to_trained"]; r = res["restw"]["median"]
    verdict = {}
    verdict["sanity_emb_restw_zero"] = all(abs(r[k]) <= 0.02 for k in ("emb-trained", "emb-random") if r[k] == r[k])
    if d["random"] != d["random"] or d["random"] <= 0:
        verdict["E2a"] = "untestable (no trained or random effect at diffw)"
    else:
        q = d["emb-random"] / d["random"]
        verdict["emb-random / random at diffw"] = q
        verdict["E2a"] = ("token identity suffices" if q >= 0.8 else
                          "untrained processing adds" if q <= 0.5 else "intermediate")
    verdict["E2b emb-trained >= emb-random at diffw"] = bool(res["diffw"]["median"]["emb-trained"] >=
                                                           res["diffw"]["median"]["emb-random"])
    res["verdict"] = verdict
    out = os.path.join(ROOT, "runs/p2-h085e2-test")
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "score.json"), "w"), indent=1)
    txt = json.dumps(res, indent=1)
    open(os.path.join(out, "score.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
