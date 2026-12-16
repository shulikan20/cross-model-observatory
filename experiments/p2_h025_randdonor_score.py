"""D-047 audit of H-025 (FINDINGS 2026-12-16, written before results). Same per-cell statistic as p2_h025_score.py,
(E(a1) - E(shuffled)) / (own_P - own_Q) with |own_P - own_Q| >= 0.5, pooled by donor group: self, trained
cross-model (task map / bank map), random-init donor (task / bank). Reading on the task map: generic if
random >= 0.5 x trained cross-model, donor-specific if <= 0.2 x."""
import glob
import json
import sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-integration-latent-randdonor"
g = {}
for p in glob.glob(f"{run}/B_*.json"):
    R = json.load(open(p)); B = R["B"]
    for r in R["rows"]:
        d = r["own_P"] - r["own_Q"]
        if abs(d) < 0.5:
            continue
        for k, c in r["cells"].items():
            pa = k.split("|"); A = pa[0]; mk = pa[2] if len(pa) > 2 else "bank"
            grp = "self" if A == B else (f"random_{mk}" if A.startswith("rand") else f"trained_{mk}")
            g.setdefault(grp, []).append((c["a1.0"] - c["shuffled"]) / d)
out = {k: dict(mean=float(np.mean(v)), median=float(np.median(v)), n=len(v)) for k, v in sorted(g.items())}
t, r = out["trained_task"]["mean"], out["random_task"]["mean"]
out["ratio random/trained (task, mean)"] = r / t if t else float("nan")
out["reading"] = "generic" if r >= 0.5 * t else ("donor-specific" if r <= 0.2 * t else "intermediate")
print(json.dumps(out, indent=1)); open(f"{run}/score.txt", "w").write(json.dumps(out, indent=1) + "\n")
