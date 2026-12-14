"""Score K-locus (FINDINGS 2026-12-14 expectations): medians per model x rule x band x target; K0-K3 and the H-052 kill."""
import glob
import json
import os
import sys

import numpy as np

run = sys.argv[1]
res = {"K1": [], "K2": [], "K3": [], "kill": []}; k0 = True; bstar_rel = {}
for p in sorted(glob.glob(os.path.join(run, "*.json"))):
    d = json.load(open(p)); m = d["model"]; L = d["L"]
    rows = [r for r in d["rows"] if r.get("used")]
    nb = len(d["bands"]) - 1; B = [f"b{j}" for j in range(nb)]
    cnt = {"K1": 0, "K2": 0, "K3": 0, "dist": 0}; nrule = 0
    print(f"== {m} (L {L})")
    for rule in sorted({r["rule"] for r in rows}):
        R = [r for r in rows if r["rule"] == rule]
        if len(R) < 5:
            print(f"  {rule}: n {len(R)} too few"); continue
        nrule += 1
        med = lambda k: float(np.median([r[k] for r in R]))
        if abs(med("sham") - 1) > 0.02:
            k0 = False
        for g in ("kv_rule", "attn_q", "mlp_q"):
            print(f"  {rule:7s} n{len(R):3d} {g:8s} " + " ".join(f"{med(f'{g}|{b}'):5.2f}" for b in B + ['all'])
                  + " | noise " + " ".join(f"{med(f'{g}_noise|{b}'):5.2f}" for b in B))
        kv = [med(f"kv_rule|{b}") for b in B]
        j = int(np.argmin(kv))
        single = kv[j] <= 0.3 and all(v >= 0.7 for i, v in enumerate(kv) if i != j)
        if single:
            cnt["K1"] += 1; bstar_rel.setdefault(m, []).append((rule, j))
            if med(f"attn_q|b{j}") <= 0.3:
                cnt["K2"] += 1
            if any(med(f"mlp_q|b{i}") <= 0.3 for i in range(j + 1, nb)) and all(med(f"mlp_q|b{i}") >= 0.7 for i in range(j)):
                cnt["K3"] += 1
            if med(f"kv_rule_noise|b{j}") < 0.7 or med(f"attn_q_noise|b{j}") < 0.7:
                k0 = False
        if all(v >= 0.7 for v in kv):
            cnt["dist"] += 1
    for k in ("K1", "K2", "K3"):
        if nrule and cnt[k] >= max(2, int(np.ceil(2 * nrule / 3))):
            res[k].append(m)
    if nrule and cnt["dist"] >= max(2, int(np.ceil(2 * nrule / 3))):
        res["kill"].append(m)
    print(f"  rules {nrule}: K1 {cnt['K1']} K2 {cnt['K2']} K3 {cnt['K3']} distributed {cnt['dist']}; b* = {bstar_rel.get(m)}")
print(f"K0 (sham, noise at b*): {k0}")
for k, v in res.items():
    print(f"{k}: {v}")
