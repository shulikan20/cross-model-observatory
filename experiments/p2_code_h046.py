"""H-046 held-out scorer (FINDINGS 2026-12-14, written before the run). Fixed f 0.75, alpha 2; nl targets."""
import glob, json
import numpy as np
import sys
run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-code-generalise-confirm"
ok_models = 0
for p in sorted(glob.glob(f"{run}/*.json")):
    if p.endswith("score.json"):
        continue
    d = json.load(open(p)); m = d["model"]; ok = 0
    for r in ("maxmin", "opswap", "pk5"):
        U = [x for x in d["rows"] if x["rule"] == r and x["kind"] == "nl" and x["used"]]
        if len(U) < 5:
            print(m, r, "n", len(U), "(too few)"); continue
        c, o, q = (float(np.median([x[f"{k}|0.75|2"] for x in U])) for k in ("code", "other", "rand"))
        p_ = c >= 0.3 and c >= max(o, q) + 0.2; ok += p_
        print(f"{m} {r} n {len(U)} code {c:.2f} other {o:.2f} rand {q:.2f} -> {p_}")
    ok_models += ok >= 2
print("H-046 (>= 2 rules in >= 2 of 3 models):", ok_models >= 2)
if "models" in run:  # 2026-12-14: held-out-models reading (FINDINGS 2026-12-14, written before that run)
    print("H-046 on held-out models (>= 2 rules in >= 2 of 4):", ok_models >= 2)
