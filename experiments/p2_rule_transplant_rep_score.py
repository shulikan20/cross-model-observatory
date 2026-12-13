"""Score H-031: replacement contrast (rep_c - rep_f) minus shuffled-map contrast, best layer pair per rule x donor x group."""
import json, glob, sys
import numpy as np
from collections import defaultdict
Q = {"qwen0.5b", "qwen1.5b", "qwen3b"}
run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-rule-transplant-op-rep"
agg, ctrl_agg, sanity = defaultdict(list), defaultdict(list), []
for p in sorted(glob.glob(run + "/*.json")):
    R = json.load(open(p)); B = R["recipient"]; S = R["summary"]
    cells = defaultdict(dict)
    for k, v in S.items():
        parts = k.split("|")
        if len(parts) != 5:
            continue
        rule, A, lay, g, vn = parts; cells[(rule, A, lay, g)][vn] = v["mean"]
    best, bestc = defaultdict(lambda: -9), {}
    for (rule, A, lay, g), c in cells.items():
        if "rep_c" not in c:
            continue
        rep, sh = c["rep_c"] - c["rep_f"], c["repsh_c"] - c["repsh_f"]
        if A == B and "a1" in c:
            sanity.append(rep - c["a1"])
        if rep - sh > best[(rule, A, g)]:
            best[(rule, A, g)] = rep - sh; bestc[(rule, A, g)] = sh
    for (rule, A, g), v in best.items():
        kind = "self" if A == B else ("qwen-qwen" if A in Q and B in Q else "cross-fam")
        agg[(kind, g)].append(v); ctrl_agg[(kind, g)].append(bestc[(rule, A, g)])
for k in sorted(agg):
    print(f"{k[0]:9s} {k[1]:6s} n={len(agg[k]):3d} median(rep-repsh)={np.median(agg[k]):+.3f}  repsh median={np.median(ctrl_agg[k]):+.3f}")
print(f"self sanity |rep - a1| median {np.median(np.abs(sanity)) if sanity else float('nan'):.3f}")
