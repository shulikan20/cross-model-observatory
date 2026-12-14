"""A-gen2 scorer (FINDINGS 2026-12-14 expectations): maxmin code on everyday comparisons, per model and dimension."""
import glob, json
import numpy as np
from experiments.p2_code_generalise import OBJ
dim = {}
for lo, hi, more, less in OBJ:
    dim[lo] = dim[hi] = more
n_ok = 0
import sys
RUN, KIND = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("runs/p2-code-obj", "obj")
for p in sorted(glob.glob(f"{RUN}/*.json")):
    if p.endswith("score.json"):
        continue
    d = json.load(open(p)); m = d["model"]
    U = [r for r in d["rows"] if r["rule"] == "maxmin" and r["kind"] == KIND and r["used"]]
    md = lambda k, R=U: float(np.median([r[k] for r in R]))
    print(m, "n", len(U), {f: {al: (round(md(f"code|{f}|{al}"), 2), round(md(f"other|{f}|{al}"), 2), round(md(f"rand|{f}|{al}"), 2))
                                for al in ("1", "2")} for f in ("0.5", "0.75")})
    c, o, q = md("code|0.75|2"), md("other|0.75|2"), md("rand|0.75|2")
    ok = len(U) >= 10 and c >= 0.3 and c >= max(o, q) + 0.2; n_ok += ok
    print("   D1 at f 0.75 alpha 2:", ok, "| by dimension:",
          {dm: round(float(np.median([r["code|0.75|2"] for r in U if dim[r["ab"][0]] == dm])), 2)
           for dm in sorted({dim[r["ab"][0]] for r in U})})
print("D1 (>= 2 of 3 models):", n_ok >= 2)
