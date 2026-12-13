"""H-020/H-024 confirmatory scorer (FINDINGS 2026-12-13 ~03:10). For every (rule, donor A, recipient B, token group g)
the layer pair is the one that maximised a1 - max(control) on VAL (runs/p2-rule-transplant + -op); the TEST value is
read at that pair. No selection on test."""
import glob, json, sys
from collections import defaultdict
import numpy as np
Q = {"qwen0.5b", "qwen1.5b", "qwen3b"}


def cells(d):
    out = {}
    for p in glob.glob(d + "/*.json"):
        R = json.load(open(p)); B = R["recipient"]; c = defaultdict(dict)
        for k, v in R["summary"].items():
            parts = k.split("|")
            if len(parts) == 5:
                c[tuple(parts[:4])][parts[4]] = v["mean"]
        for (rule, A, lay, g), x in c.items():
            if "a1" in x:
                out[(rule, A, B, g, lay)] = x["a1"] - max(x.get(y, 0) for y in ("randrot", "noise", "shuffit"))
    return out


val = {**cells("runs/p2-rule-transplant"), **cells("runs/p2-rule-transplant-op")}
test = cells(sys.argv[1] if len(sys.argv) > 1 else "runs/p2-rule-transplant-test")
choice = {}
for (rule, A, B, g, lay), v in val.items():
    k = (rule, A, B, g)
    if v > choice.get(k, (-9, None))[0]:
        choice[k] = (v, lay)
agg = defaultdict(list); aggv = defaultdict(list)
for (rule, A, B, g), (v, lay) in choice.items():
    t = test.get((rule, A, B, g, lay))
    if t is None:
        continue
    kind = "self" if A == B else ("qwen-qwen" if A in Q and B in Q else "cross-fam")
    agg[(rule.split("/")[0], kind, g)].append(t); aggv[(rule.split("/")[0], kind, g)].append(v)
for k in sorted(agg):
    print(f"{k[0]:9s} {k[1]:9s} {k[2]:6s} n={len(agg[k]):3d}  test median {np.median(agg[k]):+.2f}   (val, same cells {np.median(aggv[k]):+.2f})")
op_x = agg[("operator", "qwen-qwen", "restw")] + agg[("operator", "cross-fam", "restw")]
lab_x = agg[("classify1", "qwen-qwen", "diffw")] + agg[("classify1", "cross-fam", "diffw")]
op_self = [t for (rule, A, B, g), (v, lay) in choice.items() if rule.startswith("operator") and A == B and B in ("qwen1.5b", "qwen3b") and g == "restw"
           for t in [test.get((rule, A, B, g, lay))] if t is not None]
print(f"C1 classify1 diffw cross-model median {np.median(lab_x):+.2f} (>=0.60)")
print(f"C2 operator restw cross-model median {np.median(op_x):+.2f} (<=0.10); kill >=0.25")
print(f"C3 operator restw self, qwen1.5b/3b median {np.median(op_self):+.2f} (>=0.20)")
