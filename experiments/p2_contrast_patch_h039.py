"""Score H-039 (FINDINGS 2026-12-13 H-039 expectations N0-N3; written before results)."""
import glob, json, sys
import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-contrast-patch"
rows = [r for p in glob.glob(run + "/B_*.json") for r in json.load(open(p))["rows"] if r.get("used")]
med = lambda k, rr=rows: float(np.median([r[k] for r in rr if k in r])) if any(k in r for r in rr) else None
names = ("own|1", "diff_out|1", "diff_out|2", "diff_sign|1", "diff_sign|2", "ridge|1", "ridge|2", "rand|1", "rand|2", "other|1", "other|2")
out = {k: med(k) for k in names}
out["n"] = len(rows)
a = max((1, 2), key=lambda a: out[f"diff_out|{a}"])
s = max((1, 2), key=lambda a: out[f"diff_sign|{a}"])
SIGN = ("operator/plusk", "operator/plus2", "operator/times1")
osign = [r for r in rows if r.get("other_key") in SIGN]
onew = [r for r in rows if r.get("other_key") and r["other_key"] not in SIGN]
out["other_sign|1"], out["other_new|1"] = med("other|1", osign), med("other|1", onew)
out["n_other_sign"], out["n_other_new"] = len(osign), len(onew)
out["per_rule"] = {k: {c: med(c, [r for r in rows if r["key"] == k]) for c in ("own|1", f"diff_out|{a}", f"diff_sign|{s}", f"rand|{a}")}
                   | {"n": sum(r["key"] == k for r in rows)} for k in sorted({r["key"] for r in rows})}
out["per_B"] = {B: med(f"diff_out|{a}", [r for r in rows if r["B"] == B]) for B in sorted({r["B"] for r in rows})}
out["N0"] = out["own|1"] >= 0.8 and out["n"] >= 30
out["N1"] = out[f"diff_out|{a}"] >= 0.5 and out[f"diff_out|{a}"] >= out[f"rand|{a}"] + 0.3
out["N2_diff_sign_best"] = out[f"diff_sign|{s}"]
out["N3"] = out["other_sign|1"] is not None and out["other_sign|1"] <= 0.2
out["H-039"] = "uninterpretable" if not out["N0"] else ("supported (val)" if out["N1"] else "killed")
print(json.dumps(out, indent=1))
json.dump(out, open(run + "/h039.json", "w"), indent=1)
