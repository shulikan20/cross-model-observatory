"""T16: parity-alone learning time vs readout scale at two SGD learning rates (paired by initialisation)."""
import json, glob, collections, numpy as np
rng = np.random.default_rng(0); D = collections.defaultdict(dict); cap = {}
for f in glob.glob("runs/T16_bittf_scale/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; cap[c["arm"]] = c["steps"]; D[c["arm"]][c["init_seed"]] = next((l["step"] for l in r["log"] if l["accA0"] >= 0.9), c["steps"])
for a in sorted(D):
    b = D[a.split("_")[0] + "_s1"]; v = np.array([np.log(b[s] / D[a][s]) for s in sorted(b) if s in D[a]]); q = np.percentile(np.median(rng.choice(v, (10000, len(v))), 1), [2.5, 97.5])
    print(f"{a:12s} median T {np.median(list(D[a].values())):6.0f} capped {sum(t==cap[a] for t in D[a].values())}/{len(D[a])} | speed-up vs s1 x{np.exp(np.median(v)):.2f} [{np.exp(q[0]):.2f},{np.exp(q[1]):.2f}]")
