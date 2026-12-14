"""Score Dyn-2 (FINDINGS 2026-12-14 Dyn-2 expectations). Usage: python3 experiments/p2_dyn_collateral_score.py [RUN]"""
import glob
import json
import os
import sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-dyn-collateral"
K = ["none", "neutral", "repeat", "plain", "corr", "ign"]
c1, c2, c3, c0 = {}, {}, {}, True
for f in sorted(glob.glob(os.path.join(run, "*.json"))):
    if f.endswith(("config.json", "results.json")):
        continue
    d = json.load(open(f)); m = d["model"]; L = d["L"]
    for tr in sorted({r["triple"] for r in d["rows"]}):
        for role in "TS":
            R = [r for r in d["rows"] if r["triple"] == tr and r["role"] == role and r["used"]]
            if len(R) < 5:
                print(f"{m:11s} {tr:20s} {role}: {len(R)} usable items, skipped"); continue
            med = {k: float(np.median([r["E|" + k] for r in R])) for k in K}
            lay = int(round(0.75 * L))
            co = {k: float(np.median([r["coord|" + k][lay] for r in R])) for k in K}
            print(f"{m:11s} {tr:20s} {role} n={len(R):2d} E " + " ".join(f"{k} {med[k]:+.2f}" for k in K)
                  + " | coord@.75 " + " ".join(f"{co[k]:+.2f}" for k in K))
            if role == "T":
                c0 &= abs(med["neutral"] - 1) <= 0.25
                c1.setdefault(tr, []).append(med["plain"] <= med["neutral"] - 0.15)
                c2.setdefault(tr, []).append(med["plain"] <= med["neutral"] - 0.15 and med["repeat"] - med["plain"] >= 0.15)
                c3.setdefault(m, []).append(med["ign"] <= med["plain"] - 0.10)
print("C0 neutral sanity:", "met" if c0 else "not met")
for tr in c1:
    print(f"C1 {tr}: {sum(c1[tr])}/{len(c1[tr])} models -> {'met' if sum(c1[tr]) >= 2 else 'not met'};"
          f" C2 {sum(c2[tr])}/{len(c2[tr])} -> {'met' if sum(c2[tr]) >= 2 else 'not met'}")
n3 = sum(any(v) for v in c3.values())
print(f"C3 ignore spill-over (any triple) in {n3}/{len(c3)} models -> {'met' if n3 >= 2 else 'not met'}")
