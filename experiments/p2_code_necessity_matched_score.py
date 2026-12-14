"""Score A-nec2 (FINDINGS 2026-12-14): medians per model x rule; S1 reading."""
import glob
import json
import os
import sys

import numpy as np

run = sys.argv[1]
special, same = [], []
for p in sorted(glob.glob(os.path.join(run, "*.json"))):
    d = json.load(open(p)); m = d["model"]
    rows = [r for r in d["rows"] if r.get("used")]
    ok = 0; eq = 0; nr = 0
    for rule in sorted({r["rule"] for r in rows}):
        R = [r for r in rows if r["rule"] == rule]
        if len(R) < 5:
            continue
        nr += 1
        med = {k: float(np.median([r[k] for r in R])) for k in ("code", "matched", "matched2", "dfull", "share", "cos_w_u")}
        mm = (med["matched"] + med["matched2"]) / 2
        ok += mm >= med["code"] + 0.3; eq += abs(mm - med["code"]) <= 0.15
        print(f"{m:11s} {rule:7s} n{len(R):3d} | code {med['code']:5.2f} matched {med['matched']:5.2f}/{med['matched2']:5.2f} "
              f"dfull {med['dfull']:5.2f} | share {med['share']:.3f} |cos(w,u)| {med['cos_w_u']:.3f}")
    if nr and ok >= 2:
        special.append(m)
    if nr and eq >= 2:
        same.append(m)
print(f"S1 (matched >= code + 0.3 in >= 2 rules): {special} -> {'met' if len(special) >= 2 else 'not met'}")
print(f"S2 (matched within 0.15 of code in >= 2 rules): {same} -> {'met' if len(same) >= 2 else 'not met'}")
