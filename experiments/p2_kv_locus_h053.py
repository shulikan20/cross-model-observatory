"""H-053 (pre-registered 2026-12-14): a localized attention read-in of the rule into the query positions.
Per model and rule with n >= 5 used items: window = the two adjacent eighths with the lowest summed median attn_q E.
Rule passes if min attn_q in the window <= 0.5, every attn_q outside the window >= 0.6, the window lies within b3-b6
(37.5-87.5% depth), and size-matched noise attn_q in the window >= 0.7. Model passes if >= 2/3 of its eligible rules
pass (and >= 2 eligible). Reported: window position and the minimum mlp_q after the window (descriptive)."""
import glob
import json
import os
import sys

import numpy as np

out = {}
for run in sys.argv[1:]:
    for p in sorted(glob.glob(os.path.join(run, "*.json"))):
        d = json.load(open(p)); m = d["model"]
        rows = [r for r in d["rows"] if r.get("used")]
        nb = len(d["bands"]) - 1
        res = []
        for rule in sorted({r["rule"] for r in rows}):
            R = [r for r in rows if r["rule"] == rule]
            if len(R) < 5:
                continue
            med = lambda k: float(np.median([r[k] for r in R]))
            a = [med(f"attn_q|b{j}") for j in range(nb)]; nz = [med(f"attn_q_noise|b{j}") for j in range(nb)]
            mlp = [med(f"mlp_q|b{j}") for j in range(nb)]
            j = int(np.argmin([a[i] + a[i + 1] for i in range(nb - 1)])); W = [j, j + 1]
            ok = (min(a[i] for i in W) <= 0.5 and all(a[i] >= 0.6 for i in range(nb) if i not in W)
                  and 3 <= j and j + 1 <= 6 and all(nz[i] >= 0.7 for i in W))
            res.append(ok)
            print(f"{m:11s} {rule:7s} n{len(R):3d} attn " + " ".join(f"{v:5.2f}" for v in a) + f" | window b{j}-b{j+1} "
                  f"{'PASS' if ok else 'fail'} | min mlp after {min(mlp[j + 2:]) if j + 2 < nb else float('nan'):.2f}")
        if len(res) >= 2:
            out[m] = sum(res) >= np.ceil(2 * len(res) / 3)
            print(f"   {m}: {sum(res)}/{len(res)} rules -> {'PASS' if out[m] else 'fail'}")
        else:
            print(f"   {m}: not eligible ({len(res)} rules)")
print("model passes:", out)
