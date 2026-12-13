"""Score the mid-depth patch run (FINDINGS 2026-12-13 mid-depth expectations M0-M2; written before results)."""
import glob, json, sys
import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-mid-patch"
rows = [r for p in glob.glob(run + "/B_*.json") for r in json.load(open(p))["rows"] if r.get("used") and r["f"] == 0.5]
med = lambda k, rr=rows: float(np.median([r[k] for r in rr if k in r]))
out = {k: med(k) for k in ("own|1", "diff_out|1", "diff_out|2", "other|1", "other|2", "ridge|1", "ridge|2", "rand|1", "rand|2")}
out["n"] = len(rows)
a = max((1, 2), key=lambda a: out[f"diff_out|{a}"])
out["best_alpha"] = a
d, rg = out[f"diff_out|{a}"], out[f"ridge|{a}"]
out["per_B"] = {B: med(f"diff_out|{a}", [r for r in rows if r["B"] == B]) for B in sorted({r["B"] for r in rows})}
out["M0"] = out["own|1"] >= 0.8
out["M1"] = d >= 0.4 and d >= out["ridge|1"] + 0.2
out["M2"] = abs(d - rg) <= 0.1
print(json.dumps(out, indent=1))
json.dump(out, open(run + "/mid_score.json", "w"), indent=1)
