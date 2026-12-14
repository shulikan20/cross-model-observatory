"""Score Dyn-2 v2 capture (FINDINGS 2026-12-14 v2 expectations)."""
import glob
import json
import os
import sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-dyn-capture"
K = ["Tonly", "none", "fact", "rule3", "repeat", "plain", "corr", "ign"]
sm = lambda v: np.exp(np.array(v) - np.max(v)) / np.exp(np.array(v) - np.max(v)).sum()
v1, v2, v3 = {}, {}, []
for f in sorted(glob.glob(os.path.join(run, "*.json"))):
    if f.endswith("config.json"):
        continue
    d = json.load(open(f)); m = d["model"]
    for tr in sorted({r["triple"] for r in d["rows"]}):
        for role in "TS":
            R = [r for r in d["rows"] if r["triple"] == tr and r["role"] == role]
            if not R:
                continue
            P = {k: np.median([sm(r[k]) for r in R], 0) for k in K}  # median share per candidate [Tc, Tf, Sx, Sy]
            own = (0, 1) if role == "T" else (2, 3)
            oth = (2, 3) if role == "T" else (0, 1)
            cap = {k: float(np.median([sm(r[k])[list(oth)].sum() for r in R])) for k in K}
            print(f"{m:11s} {tr:22s} {role} n={len(R):2d} capture " + " ".join(f"{k} {cap[k]:.2f}" for k in K))
            print(" " * 37 + "shares Tc/Tf/Sx/Sy  " + "  ".join(f"{k}:" + "/".join(f"{x:.2f}" for x in P[k]) for k in ["Tonly", "none", "plain", "ign"]))
            if role == "T":
                ok1 = cap["none"] - cap["Tonly"] >= 0.20
                v1.setdefault(tr, []).append(ok1)
                if ok1:
                    sy = np.median([sm(r["plain"])[3] - sm(r["plain"])[2] for r in R])
                    v2.setdefault(tr, []).append(sy > 0)
                v3.append(abs(cap["fact"] - cap["none"]) <= 0.10)
for tr in v1:
    print(f"V1 {tr}: {sum(v1[tr])}/{len(v1[tr])} -> {'met' if sum(v1[tr]) >= 2 else 'not met'};  V2 {sum(v2.get(tr, []))}/{len(v2.get(tr, []))}")
print(f"V3 fact within 0.10: {sum(v3)}/{len(v3)}")
