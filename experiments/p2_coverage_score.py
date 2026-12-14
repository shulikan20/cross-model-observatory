"""Score the A-cov run (FINDINGS 2026-12-14 expectations): medians over (A,B) pairs and twins, per rule."""
import json, glob, sys
import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-coverage-xf"
rows = [r for f in sorted(glob.glob(f"{run}/B_*.json")) for r in json.load(open(f))["rows"] if r.get("used")]
conds = ["own|1", "diff_out|2", "diff_in|1", "diff_in|2", "mean_in|1", "mean_in|2", "other_in|2", "rand|2"]
res = {}
print(f"{'rule':16s} n  " + " ".join(f"{c:>10s}" for c in conds))
for key in sorted({r["key"] for r in rows}):
    R = [r for r in rows if r["key"] == key]
    med = {c: float(np.median([r[c] for r in R if c in r])) if any(c in r for r in R) else float("nan") for c in conds}
    res[key] = dict(n=len(R), **med)
    print(f"{key.split('/')[1]:16s} {len(R):3d} " + " ".join(f"{med[c]:10.2f}" for c in conds))
old = ["operator/maxmin", "operator/sqswap", "operator/tens"]
c1 = [k for k in old if k in res and res[k]["diff_in|2"] >= 0.5 and res[k]["diff_in|2"] >= res[k]["diff_out|2"] + 0.25
      and res[k]["other_in|2"] <= 0.25]
print("C1 rules met:", c1, "->", len(c1) >= 2)
c2 = [k for k in res if res[k]["diff_in|2"] >= max(res[k]["mean_in|1"], res[k]["mean_in|2"]) + 0.10]
print("C2 rules where A adds beyond B's rule vector:", c2)
print("Kill (not mappable even in-type):", all(res[k]["diff_in|2"] <= 0.3 for k in old if k in res))
json.dump(res, open(f"{run}/score.json", "w"), indent=1)
