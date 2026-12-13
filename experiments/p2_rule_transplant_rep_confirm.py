"""H-031 confirmatory scorer (written before the test run). Layer pair chosen on VAL per (rule, donor, recipient, group)
by rep - repsh; the test value is read at that layer pair. Cell = (rule, donor, recipient); bootstrap over cells."""
import json, glob, sys
import numpy as np
from collections import defaultdict
Q = {"qwen0.5b", "qwen1.5b", "qwen3b"}
VAL, TEST = "runs/p2-rule-transplant-op-rep", sys.argv[1] if len(sys.argv) > 1 else "runs/p2-rule-transplant-op-rep-test"


def cells(run):
    out = {}
    for p in glob.glob(run + "/*.json"):
        R = json.load(open(p)); B = R["recipient"]; c = defaultdict(dict)
        for k, v in R["summary"].items():
            parts = k.split("|")
            if len(parts) == 5:
                rule, A, lay, g, vn = parts; c[(rule, A, B, g, lay)][vn] = v["mean"]
        for k, d in c.items():
            if "rep_c" in d:
                out[k] = d["rep_c"] - d["rep_f"] - (d["repsh_c"] - d["repsh_f"])
    return out


v, t = cells(VAL), cells(TEST)
choice = {}
for (rule, A, B, g, lay), x in v.items():
    if x > choice.get((rule, A, B, g), (-9, None))[0]:
        choice[(rule, A, B, g)] = (x, lay)
res = defaultdict(list)
for (rule, A, B, g), (_, lay) in choice.items():
    if (rule, A, B, g, lay) not in t:
        continue
    kind = "self" if A == B else ("qwen-qwen" if A in Q and B in Q else "cross-fam")
    res[(kind, g)].append(((rule, A, B), t[(rule, A, B, g, lay)]))
rng = np.random.default_rng(0)
def boot(x):
    x = np.array(x); return np.percentile([np.median(rng.choice(x, len(x))) for _ in range(4000)], [2.5, 97.5])
for k in sorted(res):
    x = [val for _, val in res[k]]
    print(f"{k[0]:9s} {k[1]:6s} n={len(x):3d} median {np.median(x):+.3f} CI {np.round(boot(x), 3)}")
qq = np.median([x for _, x in res[("qwen-qwen", "restw")]]); xf = [x for _, x in res[("cross-fam", "restw")]]
print(f"C1 cross-fam restw median {np.median(xf):+.3f} (>=0.08) CI lo {boot(xf)[0]:+.3f} (>0.03)")
print(f"C2 ratio cross/qq {np.median(xf) / qq:.2f} (>=0.5)")
for B in ("qwen1.5b", "qwen3b"):
    d = defaultdict(dict)
    for kind in ("qwen-qwen", "cross-fam"):
        for (rule, A, BB), x in res[(kind, "restw")]:
            if BB == B:
                d[rule].setdefault(kind, []).append(x)
    diffs = [np.median(d[r]["qwen-qwen"]) - np.median(d[r]["cross-fam"]) for r in d if len(d[r]) == 2]
    print(f"C3 {B}: from-Qwen minus from-non-Qwen, median over rules {np.median(diffs):+.3f} (|.|<=0.05)")
