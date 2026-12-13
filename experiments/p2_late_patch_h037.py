"""Score H-037 (FINDINGS 2026-12-13 H-037 expectations Q0-Q3; written before the test results)."""
import glob, json, sys
import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-late-patch-test"
rows = [r for p in glob.glob(run + "/B_*.json") for r in json.load(open(p))["rows"] if r.get("used") and r["f"] == 0.75]
med = lambda k, rr=rows: float(np.median([r[k] for r in rr if k in r]))
out = {k: med(k) for k in ("own|1", "diff_out|1", "diff_out|2", "other|1", "other|2", "ridge|1", "ridge|2", "rand|1", "rand|2")}
out["n"] = len(rows)
out["per_B"] = {B: med("diff_out|2", [r for r in rows if r["B"] == B]) for B in sorted({r["B"] for r in rows})}
out["Q0"] = out["own|1"] >= 0.8
out["Q1"] = out["diff_out|2"] >= 0.5 and out["diff_out|2"] >= out["rand|2"] + 0.3
out["Q2"] = out["ridge|1"] <= 0.15
out["Q3"] = all(v >= 0.4 for v in out["per_B"].values())
out["H-037"] = "uninterpretable" if not out["Q0"] else ("confirmed" if out["Q1"] else "refuted")
print(json.dumps(out, indent=1))
json.dump(out, open(run + "/h037.json", "w"), indent=1)
