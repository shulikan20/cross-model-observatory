"""Score H-040 (FINDINGS 2026-12-13 H-040 expectations F0-F2; written before results)."""
import glob, json, sys
import numpy as np
from scipy.stats import spearmanr

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-footprint-patch"
rows = [r for p in glob.glob(run + "/B_*.json") for r in json.load(open(p))["rows"] if r.get("used")]
NEW = {"operator/pk5", "operator/off10", "operator/maxmin", "operator/sqswap", "operator/tens", "operator/abab"}
med = lambda k, rr: float(np.median([r[k] for r in rr if k in r]))
per = {}
for k in sorted({r["key"] for r in rows}):
    rr = [r for r in rows if r["key"] == k]
    per[k] = dict(n=len(rr), rel=med("rel", rr), own=med("own|1", rr), ridge1=med("ridge|1", rr), ridge2=med("ridge|2", rr),
                  diff2=med("diff_out|2", rr), rand2=med("rand|2", rr), new=k in NEW)
inc = [k for k, v in per.items() if v["n"] >= 8 and v["own"] >= 0.8]
sp = lambda ks, y: float(spearmanr([per[k]["rel"] for k in ks], [y(per[k]) for k in ks])[0]) if len(ks) >= 3 else None
out = dict(per_rule=per, included=inc, n_included=len(inc),
           rho_ridge1=sp(inc, lambda v: v["ridge1"]),
           rho_adv=sp(inc, lambda v: v["diff2"] - v["ridge2"]),
           rho_ridge1_new=sp([k for k in inc if per[k]["new"]], lambda v: v["ridge1"]))
out["F0"] = len(inc) >= 7
out["F1"] = out["rho_ridge1"] is not None and out["rho_ridge1"] >= 0.5
out["F1_kill"] = out["rho_ridge1"] is not None and out["rho_ridge1"] < 0.2
out["F2"] = out["rho_adv"] is not None and out["rho_adv"] <= -0.3
out["H-040"] = "uninterpretable" if not out["F0"] else ("confirmed" if out["F1"] else ("refuted" if out["F1_kill"] else "inconclusive"))
print(json.dumps(out, indent=1))
json.dump(out, open(run + "/h040.json", "w"), indent=1)
