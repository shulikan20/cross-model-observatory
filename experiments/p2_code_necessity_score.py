"""Score A-nec (FINDINGS 2026-12-14 expectations): medians per model x rule x kind x site; N0, N1, H-048 kill."""
import glob
import json
import os
import sys

import numpy as np

run = sys.argv[1]
DIRS = ["sham", "rand", "other", "code", "full"]
out, n1_models, kill_models, n0 = {}, [], [], True
for p in sorted(glob.glob(os.path.join(run, "*.json"))):
    if p.endswith("score.json"):
        continue
    d = json.load(open(p)); m = d["model"]; sites = list(d["sites"])
    rows = [r for r in d["rows"] if r.get("used")]
    passing_rules, band_code_all = 0, []
    for rule in sorted({r["rule"] for r in rows}):
        for kind in ("in", "nl"):
            R = [r for r in rows if r["rule"] == rule and r["kind"] == kind]
            if not R:
                continue
            for s in sites:
                med = {k: float(np.median([r[f"{k}|{s}"] for r in R])) for k in DIRS}
                fa = float(np.median([r[f"frac_along|{s}"] for r in R]))
                out[f"{m}|{rule}|{kind}|{s}"] = dict(n=len(R), frac_along=fa, **med)
                print(f"{m:11s} {rule:7s} {kind:3s} {s:5s} n{len(R):3d} | " + " ".join(f"{k} {med[k]:5.2f}" for k in DIRS) + f" | along {fa:.2f}")
                if abs(med["sham"] - 1) > 0.02 or med["rand"] < 0.9:
                    n0 = False
                if kind == "in" and s == "band":
                    band_code_all += [r["code|band"] for r in R]
                    if med["code"] <= 0.6 and med["rand"] >= 0.9 and med["other"] - med["code"] >= 0.2:
                        passing_rules += 1
    if passing_rules >= 2:
        n1_models.append(m)
    if band_code_all and np.median(band_code_all) >= 0.85:
        kill_models.append(m)
print(f"N0 (sham within 0.02 of 1, rand >= 0.9 everywhere): {n0}")
print(f"N1 models (band code <= 0.6, >= 2 rules): {n1_models}  -> N1 {'met' if len(n1_models) >= 2 else 'not met'}")
print(f"H-048 kill models (band code median >= 0.85): {kill_models} -> kill {'met' if len(kill_models) >= 2 else 'not met'}")
json.dump(dict(cells=out, n0=n0, n1_models=n1_models, kill_models=kill_models), open(os.path.join(run, "score.json"), "w"), indent=1)

# H-049 (pre-registered 2026-12-14): plain-language ('nl') items, band site, rules maxmin/opswap/pk5.
# A rule is eligible with n >= 5 used items; it passes if code <= 0.6, other >= code + 0.3, rand >= 0.9.
# A model is eligible with >= 2 eligible rules; it passes if >= 2 of its eligible rules pass.
h49 = {}
for key, c in out.items():
    m, rule, kind, s = key.split("|")
    if kind != "nl" or s != "band" or rule not in ("maxmin", "opswap", "pk5") or c["n"] < 5:
        continue
    ok = c["code"] <= 0.6 and c["other"] >= c["code"] + 0.3 and c["rand"] >= 0.9
    h49.setdefault(m, []).append((rule, ok))
elig = {m: v for m, v in h49.items() if len(v) >= 2}
passing = [m for m, v in elig.items() if sum(ok for _, ok in v) >= 2]
print(f"H-049: eligible models {sorted(elig)}; passing {passing}  ({len(passing)}/{len(elig)})")
for m, v in sorted(h49.items()):
    print(f"   {m}: " + ", ".join(f"{r} {'pass' if ok else 'fail'}" for r, ok in v))
