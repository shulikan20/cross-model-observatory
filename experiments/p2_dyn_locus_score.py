"""Score Dyn-4 / H-059 (FINDINGS 2026-12-14 Dyn-4 expectations)."""
import glob
import json
import os
import sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-dyn-locus"
res = {}
for f in sorted(glob.glob(os.path.join(run, "*.json"))):
    if f.endswith("config.json"):
        continue
    d = json.load(open(f)); m = d["model"]; B = list(d["bands"])
    for task in ("apply", "report"):
        R = [r for r in d["rows"] if r["task"] == task]
        med = lambda k: float(np.median([r[k] for r in R]))
        cap, To, So = med("base|cap"), med("base|T"), med("base|S")
        print(f"{m:11s} {task:6s} n={len(R)} T share: captured {cap:.2f}  T-only {To:.2f}  S-only {So:.2f}")
        for cond in ("attn_T", "mlp_T", "attn_S", "noise"):
            print(f"   {cond:7s} " + " ".join(f"{b}:{med(f'{cond}|{b}'):.2f}" for b in B))
        gate = To >= 0.6 and cap <= 0.3
        print(f"   applicability gate (T-only >= 0.6, captured <= 0.3): {'passed' if gate else 'FAILED, not interpretable'}")
        bands = [b for b in B if b != "all"]
        best = max(bands, key=lambda b: med(f"attn_T|{b}"))
        res[(m, task)] = dict(cap=cap, best=best, gain=med(f"attn_T|{best}") - cap, all=med("attn_T|all") - cap,
                              ctrl=max(max(med(f"attn_S|{b}"), med(f"noise|{b}")) for b in B) - cap,
                              mlp=max(med(f"mlp_T|{b}") for b in bands) - cap, j=bands.index(best) / len(bands))
for (m, task), r in res.items():
    s1 = r["gain"] >= 0.4 and r["ctrl"] < 0.15 and 0.375 <= r["j"] <= 0.75
    s3 = r["all"] > 0 and r["gain"] >= 0.5 * r["all"]
    print(f"{m:11s} {task:6s} best attn band {r['best']} gain {r['gain']:+.2f} (all {r['all']:+.2f}; MLP best {r['mlp']:+.2f}; "
          f"controls max {r['ctrl']:+.2f}) -> S1 {'met' if s1 else 'not met'}, S3 localised {'met' if s3 else 'not met'}")
