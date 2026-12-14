"""Score the H-069 separating test (FINDINGS 2026-12-14 'Expectations: H-069 separating test')."""
import json
import os
import sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-code-fact-h069"
CELLS = [("qwen1.5b", "mm_cond"), ("qwen3b", "mm_cond"), ("qwen3b", "mm_procf")]
res = {}
for m, t in CELLS:
    p = os.path.join(run, f"{m}.json")
    if not os.path.exists(p):
        continue
    R = [r for r in json.load(open(p))["rows"] if r["target"] == t and r["used"]]
    med = lambda k: float(np.median([r[k] for r in R])) if R and k in R[0] else float("nan")
    own = med("own|0.75|1")
    rat = lambda s, a=1: med(f"{s}|0.75|{a:g}") / own
    c = dict(n=len(R), own=own,
             P1_perp=rat(f"{t}_perp_maxmin"), par=rat(f"{t}_par_maxmin"),
             P2_dose=[rat("maxmin", a) for a in (0.5, 1, 2)],
             rivalA=dict(opswap2=rat("opswap", 2), rand2=rat("rand", 2), firstsec2=rat("firstsec", 2)))
    c["P1"] = c["P1_perp"] >= 0.5
    d = c["P2_dose"]; c["P2"] = d[1] >= 0.8 and d[0] < d[1] < d[2]
    c["rival_a"] = c["rivalA"]["opswap2"] >= 0.5 and c["rivalA"]["rand2"] >= 0.5
    c["supported"] = bool(c["P1"] and c["P2"] and not c["rival_a"])
    res[f"{m}|{t}"] = c
    print(m, t, json.dumps(c))
n = sum(c["supported"] for c in res.values())
print(f"supported cells {n}/{len(res)} -> H-069 {'supported' if n >= 2 else 'not supported'}")
json.dump(res, open(os.path.join(run, "score.json"), "w"), indent=1)
