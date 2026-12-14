"""Score A-nec2 (FINDINGS 2026-12-14): medians per model x rule x kind x site; S1/S2/S3 readings on nl, band."""
import glob
import json
import os
import sys

import numpy as np

run = sys.argv[1]
K = ("code", "matched", "matched2", "noise", "noise2", "dfull")
res = {"S1": [], "S2": [], "S3": []}
for p in sorted(glob.glob(os.path.join(run, "*.json"))):
    d = json.load(open(p)); m = d["model"]
    rows = [r for r in d["rows"] if r.get("used")]
    cnt = {"S1": 0, "S2": 0, "S3": 0}
    for rule, kind in sorted({(r["rule"], r["kind"]) for r in rows}):
        R = [r for r in rows if r["rule"] == rule and r["kind"] == kind]
        if len(R) < 5:
            continue
        sh = float(np.median([r["share"] for r in R]))
        for site in ("f75", "band"):
            med = {k: float(np.median([r[f"{k}|{site}"] for r in R])) for k in K}
            mm, nn = (med["matched"] + med["matched2"]) / 2, (med["noise"] + med["noise2"]) / 2
            print(f"{m:11s} {rule:7s} {kind:3s} {site:4s} n{len(R):3d} | " + " ".join(f"{k} {med[k]:5.2f}" for k in K) + f" | share {sh:.3f}")
            if kind == "nl" and site == "band":
                cnt["S1"] += mm >= med["code"] + 0.3; cnt["S2"] += abs(mm - med["code"]) <= 0.15; cnt["S3"] += nn >= med["code"] + 0.3
    for k in res:
        if cnt[k] >= 2:
            res[k].append(m)
print(f"S1 direction special (matched >= code+0.3, >=2 rules): {res['S1']}")
print(f"S2 share only (matched within 0.15 of code, >=2 rules): {res['S2']}")
print(f"S3 not size damage (noise >= code+0.3, >=2 rules): {res['S3']}")
