"""Score the random-donor audit of H-024 (FINDINGS 2026-12-16, written before results; D-047).
Per (classify1 rule, donor A, recipient B), token group diffw: the best layer pair by a1 - max(randrot, noise, shuffit)
(same selection for both donor kinds). Median over cells by donor kind (trained cross-model / random-init) and per
random donor; reading: generic if random >= 0.5 x trained, donor-specific if <= 0.2 x trained."""
import glob
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np  # noqa: E402

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-rule-transplant-randdonor"
best, a1raw = {}, {}
for p in glob.glob(run + "/*.json"):
    R = json.load(open(p))
    if "summary" not in R:
        continue
    B = R["recipient"]; c = defaultdict(dict)
    for k, v in R["summary"].items():
        parts = k.split("|")
        if len(parts) == 5 and parts[0].startswith("classify1/") and parts[3] == "diffw":
            c[tuple(parts[:3])][parts[4]] = v["mean"]
    for (rule, A, lay), x in c.items():
        if A == B or "a1" not in x:
            continue
        s = x["a1"] - max(x.get(y, 0) for y in ("randrot", "noise", "shuffit"))
        if s > best.get((rule, A, B), (-9,))[0]:
            best[(rule, A, B)] = (s, x["a1"], lay)
kinds = {"trained": [v for k, v in best.items() if not k[1].startswith("rand")],
         "random": [v for k, v in best.items() if k[1].startswith("rand")]}
out = {}
for kd, v in kinds.items():
    out[f"{kd} n"] = len(v)
    out[f"{kd} median a1-ctrl"] = float(np.median([x[0] for x in v])) if v else float("nan")
    out[f"{kd} median a1"] = float(np.median([x[1] for x in v])) if v else float("nan")
out["per random donor (median a1-ctrl)"] = {A: float(np.median([v[0] for k, v in best.items() if k[1] == A]))
                                            for A in sorted({k[1] for k in best if k[1].startswith("rand")})}
t, r = out["trained median a1-ctrl"], out["random median a1-ctrl"]
out["ratio"] = r / t if t else float("nan")
out["reading"] = "generic" if r >= 0.5 * t else ("donor-specific" if r <= 0.2 * t else "intermediate")
print(json.dumps(out, indent=1)); json.dump(out, open(os.path.join(run, "randdonor.json"), "w"), indent=1)
open(os.path.join(run, "score.txt"), "w").write(json.dumps(out, indent=1) + "\n")
