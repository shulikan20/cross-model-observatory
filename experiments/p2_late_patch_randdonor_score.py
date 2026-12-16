"""Score the random-donor audit of H-037/H-038 (FINDINGS 2026-12-16 entry, written before results).
Medians over used cells of diff_out|1 and diff_out|2, by donor kind (trained / random-init) and per random donor."""
import glob
import json
import sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-late-patch-xf-randdonor"
rows = [r for p in glob.glob(run + "/B_*.json") for r in json.load(open(p))["rows"] if r.get("used")]
med = lambda k, rr: float(np.median([r[k] for r in rr if k in r])) if rr else float("nan")  # noqa: E731
tr = [r for r in rows if not r["A"].startswith("rand")]
rd = [r for r in rows if r["A"].startswith("rand")]
out = {"n_trained": len(tr), "n_random": len(rd)}
for k in ("own|1", "diff_out|1", "diff_out|2", "other|1", "other|2", "rand|1", "rand|2"):
    out[f"trained {k}"] = med(k, tr); out[f"random {k}"] = med(k, rd)
out["per_random_donor diff_out|2"] = {A: med("diff_out|2", [r for r in rd if r["A"] == A]) for A in sorted({r["A"] for r in rd})}
t, r_ = out["trained diff_out|2"], out["random diff_out|2"]
out["ratio random/trained diff_out|2"] = r_ / t if t else float("nan")
out["reading"] = ("generic (random >= 0.5 x trained)" if r_ >= 0.5 * t else
                  "donor-specific (random <= 0.2 x trained)" if r_ <= 0.2 * t else "intermediate")
print(json.dumps(out, indent=1))
json.dump(out, open(run + "/randdonor.json", "w"), indent=1)
