"""Score H-038 (FINDINGS 2026-12-13 H-038 expectations R0-R2; written before the test results)."""
import glob, json, sys
import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-late-patch-xf-test"
rows = [r for p in glob.glob(run + "/B_*.json") for r in json.load(open(p))["rows"] if r.get("used")]
med = lambda k, rr=rows: float(np.median([r[k] for r in rr if k in r]))
out = {k: med(k) for k in ("own|1", "diff_out|1", "diff_out|2", "other|1", "other|2", "rand|1", "rand|2")}
out["n"] = len(rows)
nB = {B: sum(r["B"] == B for r in rows) for B in sorted({r["B"] for r in rows})}
out["n_per_B"] = nB
out["per_B"] = {B: med("diff_out|2", [r for r in rows if r["B"] == B]) for B in nB}
out["R0"] = out["own|1"] >= 0.8
out["R1"] = out["diff_out|2"] >= 0.5 and out["diff_out|2"] >= out["rand|2"] + 0.3
out["R2"] = all(v >= 0.4 for B, v in out["per_B"].items() if nB[B] >= 10)
out["H-038"] = "uninterpretable" if not out["R0"] else ("confirmed" if out["R1"] else "refuted")
print(json.dumps(out, indent=1))
json.dump(out, open(run + "/h038.json", "w"), indent=1)
