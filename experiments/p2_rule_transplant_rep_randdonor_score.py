"""D-047 audit of H-031 (FINDINGS 2026-12-16, written before results). As p2_rule_transplant_rep_score.py: per
(rule, donor, recipient, group), best layer pair of (rep_c - rep_f) - (repsh_c - repsh_f). Median for group restw by
donor kind (trained cross-model / random-init). Reading: generic if random >= 0.5 x trained, donor-specific if <= 0.2 x."""
import glob
import json
import sys
from collections import defaultdict

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-rule-transplant-op-rep-randdonor"
best = defaultdict(lambda: -9.0)
for p in sorted(glob.glob(run + "/*.json")):
    R = json.load(open(p))
    if "summary" not in R:
        continue
    B = R["recipient"]; cells = defaultdict(dict)
    for k, v in R["summary"].items():
        parts = k.split("|")
        if len(parts) == 5:
            cells[tuple(parts[:4])][parts[4]] = v["mean"]
    for (rule, A, lay, g), c in cells.items():
        if A == B or "rep_c" not in c:
            continue
        v = (c["rep_c"] - c["rep_f"]) - (c["repsh_c"] - c["repsh_f"])
        best[(rule, A, B, g)] = max(best[(rule, A, B, g)], v)
out = {}
for g in ("restw", "diffw", "both"):
    for kind in ("trained", "random"):
        v = [x for (r, A, B, gg), x in best.items() if gg == g and A.startswith("rand") == (kind == "random")]
        out[f"{g} {kind}"] = dict(median=float(np.median(v)) if v else float("nan"), n=len(v))
t, r = out["restw trained"]["median"], out["restw random"]["median"]
out["ratio restw"] = r / t if t else float("nan")
out["reading"] = "generic" if r >= 0.5 * t else ("donor-specific" if r <= 0.2 * t else "intermediate")
print(json.dumps(out, indent=1)); open(run + "/score.txt", "w").write(json.dumps(out, indent=1) + "\n")
