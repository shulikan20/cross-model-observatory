"""T27: help against no cue by reliability, paired by initialisation."""
import json, glob, collections, numpy as np
D = collections.defaultdict(dict)
for f in glob.glob("runs/T27_reliability/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; D[c["arm"]][c["init_seed"]] = (next((l["step"] for l in r["log"] if l["accA0"] >= c.get("thr", .9)), None) or c["steps"], str(c["lin"]))
print({a: (len(v), {x[1] for x in v.values()}) for a, v in D.items()})
ci = lambda v: np.percentile(np.median(np.random.default_rng(0).choice(v, (10000, len(v))), 1), [2.5, 97.5])
F = {a: np.array([np.log(D["nocue"][s][0] / D[a][s][0]) for s in sorted(D["nocue"])]) for a in D if a != "nocue"}
for a in sorted(F, key=lambda a: float(a[5:])): b = ci(F[a]); print(f"{a:9s} F {np.median(F[a]):+.2f} [{b[0]:+.2f}, {b[1]:+.2f}] x{np.exp(np.median(F[a])):.2f}")
d = F["mixed0.9"] - F["mixed1.0"]; b = ci(d); print(f"PRIMARY 0.9 minus 1.0 (paired): {np.median(d):+.2f} [{b[0]:+.2f}, {b[1]:+.2f}]")
