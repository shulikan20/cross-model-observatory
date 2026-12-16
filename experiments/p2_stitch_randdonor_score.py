"""D-047 audit of H-029/H-031 (FINDINGS 2026-12-16, written before results). Operator rows, f 0.5, recipient Qwen-1.5B:
median map_full and map_rest by donor kind (trained cross-model / random-init), plus the permuted-map control
(rand_full / rand_rest). Reading on map_full: generic if random >= 0.5 x trained, donor-specific if <= 0.2 x."""
import glob
import json
import os
import sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-stitch-arith-randdonor"
g = {}
for path in glob.glob(os.path.join(run, "B_*.json")):
    d = json.load(open(path)); B = d["B"]
    for r in d["rows"]:
        if not r.get("used") or not r["key"].startswith("operator/"):
            continue
        for cell, c in r["cells"].items():
            A, f = cell.split("|")
            if A == B or f != "0.5":
                continue
            kind = "random" if A.startswith("rand") else "trained"
            for k in ("map_full", "map_rest", "rand_full", "rand_rest", "fid_cos"):
                g.setdefault((kind, k), []).append(c[k])
            g.setdefault(("per_donor", A), []).append(c["map_full"])
out = {f"{a} {b}": dict(median=float(np.median(v)), n=len(v)) for (a, b), v in sorted(g.items())}
t, r = out["trained map_full"]["median"], out["random map_full"]["median"]
out["ratio random/trained map_full"] = r / t if t else float("nan")
out["reading"] = "generic" if r >= 0.5 * t else ("donor-specific" if r <= 0.2 * t else "intermediate")
print(json.dumps(out, indent=1)); open(os.path.join(run, "score.txt"), "w").write(json.dumps(out, indent=1) + "\n")
