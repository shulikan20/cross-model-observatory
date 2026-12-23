"""T41: gain of meanfix by batch size, and the paired change of the gain from batch 32 to 512."""
import json, glob, numpy as np
D = {}
for f in glob.glob("runs/T41_batch_repair/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; t = next((max(l["step"], 50) for l in r["log"] if l["accA0"] >= .9), None); D[c["arm"], c["bs"], c["init_seed"]] = (t or c["steps"], t is None)
S = range(19100, 19120); B = np.random.default_rng(0).integers(0, 20, (10000, 20)); ci = lambda v: (np.median(v), *np.percentile(np.median(v[B], 1), [2.5, 97.5])); F = {}
for b in (32, 128, 512):
    x, y = ([D[a, b, s] for s in S] for a in ("alone", "meanfix")); F[b] = np.log([p[0] / q[0] for p, q in zip(x, y)]); m = ci(F[b])
    print(f"batch {b}: median T {np.median([p[0] for p in x]):.0f} vs {np.median([p[0] for p in y]):.0f}, never {sum(p[1] for p in x)} vs {sum(p[1] for p in y)}, F {m[0]:+.2f} [{m[1]:+.2f}, {m[2]:+.2f}] x{np.exp(m[0]):.2f}")
print("F(32) - F(512): %+.2f [%+.2f, %+.2f]" % ci(F[32] - F[512]))
