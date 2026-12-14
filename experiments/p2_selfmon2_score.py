"""Score SM-2 (FINDINGS 2026-12-14 SM-2 expectations)."""
import glob
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-selfmon2"
A = {}
for f in sorted(glob.glob(os.path.join(run, "*.json"))):
    if f.endswith("config.json"):
        continue
    d = json.load(open(f)); mon = d["monitor"]
    for doer, res in d["res"].items():
        y = np.array([r["correct"] for r in res])
        au = lambda k: roc_auc_score(y, [r[k] for r in res]) if 0 < y.sum() < len(y) else np.nan
        A[(mon, doer)] = dict(direct=au("direct"), restate=au("restate"), rok=np.mean([r["restate_ok"] for r in res]))
        print(f"monitor {mon:11s} doer {doer:11s} direct {A[(mon, doer)]['direct']:.2f} restate {A[(mon, doer)]['restate']:.2f}"
              f" (monitor restates the right rule {A[(mon, doer)]['rok']:.2f})")
doers = sorted({k[1] for k in A})
r1 = [d for d in doers if (d, d) in A and A[(d, d)]["rok"] >= 0.7 and A[(d, d)]["restate"] >= A[(d, d)]["direct"] + 0.15]
r2 = [d for d in doers if (d, d) in A and max(A[(m, d)]["direct"] for m in doers if m != d and (m, d) in A) >= A[(d, d)]["direct"] + 0.15]
print(f"R1 restatement route helps the doer itself: {r1}")
print(f"R2 another model's direct check beats the self-report by >= 0.15: {len(r2)}/{len(doers)} {r2} -> {'met' if len(r2) >= 2 else 'not met'}")
print("kill (independent route never helps):", "met" if not r1 and not r2 else "not met")
