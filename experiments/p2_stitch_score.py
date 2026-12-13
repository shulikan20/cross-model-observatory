"""Aggregate a stitching run: median contrast per (rule family, self/cross, depth, measure), plus map fidelity."""
import json, os, sys, glob
from collections import defaultdict
import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-stitch"
agg = defaultdict(list)
for path in sorted(glob.glob(os.path.join(run, "B_*.json"))):
    d = json.load(open(path)); B = d["B"]
    for r in d["rows"]:
        if not r.get("used"):
            continue
        fam = r["key"].split("/")[0]
        for cell, c in r["cells"].items():
            A, f = cell.split("|")
            kind = "self" if A == B else "cross"
            for k, v in c.items():
                if k.endswith("_raw") or k.endswith("_c"):
                    continue
                agg[(fam, kind, f, k)].append(v)
out = {}
for (fam, kind, f, k), v in sorted(agg.items()):
    out[f"{fam}|{kind}|{f}|{k}"] = dict(median=float(np.median(v)), n=len(v))
    print(f"{fam:10s} {kind:5s} f={f:5s} {k:14s} median {np.median(v):+.3f}  n={len(v)}")
json.dump(out, open(os.path.join(run, "summary.json"), "w"), indent=1)
