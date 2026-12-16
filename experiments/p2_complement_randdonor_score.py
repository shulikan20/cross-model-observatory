"""D-047 audit of H-034 (FINDINGS 2026-12-16, written before results). Reads summary.json written by
p2_complement_latent_score.py. Per recipient at f 0.08 (H-034's depth): mean over donors of E(lat) and E(lat) - E(third)
(H-034's P1 / P2 quantities, R-only patch), by donor kind. Reading on lat - third: generic if random >= 0.5 x trained,
donor-specific if <= 0.2 x. f 0.5 reported."""
import json
import sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-complement-latent-randdonor"
S = json.load(open(run + "/summary.json"))
out = {}
for key, o in S.items():
    B, f = key.split("|")
    donors = sorted({k.split("|")[0] for k in o if "|" in k})
    for kind in ("trained", "random"):
        As = [A for A in donors if A != B and (A.startswith("rand") == (kind == "random"))]
        lat = [o[f"{A}|lat"][0] for A in As]; spec = [o[f"{A}|lat"][0] - o[f"{A}|third"][0] for A in As]
        out[f"{B}|f{f}|{kind}"] = dict(lat=float(np.mean(lat)), lat_minus_third=float(np.mean(spec)), donors=As)
    out[f"{B}|f{f}|self lat"] = o[f"{B}|lat"][0]
t = np.mean([v["lat_minus_third"] for k, v in out.items() if k.endswith("|f0.08|trained")])
r = np.mean([v["lat_minus_third"] for k, v in out.items() if k.endswith("|f0.08|random")])
out["f0.08 trained lat-third"], out["f0.08 random lat-third"] = float(t), float(r)
out["ratio"] = float(r / t) if t else float("nan")
out["reading"] = "generic" if r >= 0.5 * t else ("donor-specific" if r <= 0.2 * t else "intermediate")
print(json.dumps(out, indent=1)); open(run + "/score.txt", "w").write(json.dumps(out, indent=1) + "\n")
