"""T37: repairs under Adam, per task and learning rate."""
import json, glob, collections, numpy as np
D = collections.defaultdict(dict)
for f in glob.glob("runs/T37_adam_repair/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; t = next((max(l["step"], 25) for l in r["log"] if l["accA0"] >= .9), None)
    D[c["task"], c["lr"], c["arm"]][c["init_seed"]] = (t or c["steps"], t is None)
for k in sorted({k[:2] for k in D}):
    S = sorted(set.intersection(*[set(D[(*k, a)]) for a in ("alone", "meanfix", "both")])); X = np.random.default_rng(0).integers(0, len(S), (10000, len(S)))
    print(k, "n", len(S), {a: (int(np.median([D[(*k, a)][s][0] for s in S])), "never", sum(D[(*k, a)][s][1] for s in S)) for a in ("alone", "meanfix", "both")})
    for a in ("meanfix", "both"):
        v = np.log([D[(*k, "alone")][s][0] / D[(*k, a)][s][0] for s in S]); q = np.percentile(np.median(v[X], 1), [2.5, 97.5]); print(f"   {a:8s} F {np.median(v):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}] x{np.exp(np.median(v)):.2f}, helped {np.mean(v > 0):.2f}")
