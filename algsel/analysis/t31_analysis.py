"""T31: alone vs half-cue over learning rates; best against best."""
import json, glob, collections, numpy as np
D = collections.defaultdict(dict)
for f in glob.glob("runs/T31_lr/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; D[c["opt"], c["lr"], c["arm"]][c["init_seed"]] = next((max(l["step"], 50) for l in r["log"] if l["accA0"] >= .9), c["steps"])
B = {}
for o, l in sorted({k[:2] for k in D}, key=str):
    a, h = D[o, l, "alone"], D[o, l, "half-cue"]; S = sorted(set(a) & set(h)); v = np.log([a[s] / h[s] for s in S]); b = np.percentile(np.median(np.random.default_rng(0).choice(v, (10000, len(v))), 1), [2.5, 97.5])
    ma, mh = np.median(list(a.values())), np.median(list(h.values())); B[o, l] = (ma, mh)
    print(f"{o:5s} lr {l:<7} alone {ma:6.0f} (limit {sum(x >= 10000 for x in a.values())}) half-cue {mh:6.0f} (limit {sum(x >= 10000 for x in h.values())}) | speed-up x{np.exp(np.median(v)):.2f} [{np.exp(b[0]):.2f}, {np.exp(b[1]):.2f}] n {len(S)}")
for o in ("sgd", "adam"): ba, bh = (min(v[i] for k, v in B.items() if k[0] == o) for i in (0, 1)); print(f"{o}: best alone {ba:.0f}, best half-cue {bh:.0f}, ratio {ba / bh:.2f}")
