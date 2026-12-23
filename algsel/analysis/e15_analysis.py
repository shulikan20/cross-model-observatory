"""E15 (pre-registered in LOG 2026-12-23, 01:50 UTC): primary = median paired log(T_nocue / T_mixed), CI lower bound > 0."""
import json, glob, collections, numpy as np
D = collections.defaultdict(dict); C = json.load(open("configs/E15_tf_help.json"))
for f in glob.glob("runs/E15_tf_help/raw/*.json") + glob.glob("runs/E15b_nocue/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]
    if c["arm"] == "nocue" and c["lin"]["alpha"] != 0: continue   # E15's mislabelled duplicates of arm A
    D[c["arm"]][c["init_seed"]] = next((l["step"] for l in r["log"] if l["accA0"] >= c.get("thr", .9)), None) or c["steps"]
for a in D: print(a, len(D[a]), "median T", np.median(list(D[a].values())), "at limit", sum(v >= max(D[a].values()) and v >= 10000 for v in D[a].values()))
for b in ("nocue", "A"):
    v = np.array([np.log(D[b][s] / D["mixed0.9"][s]) for s in sorted(D[b])]); q = np.percentile(np.median(np.random.default_rng(0).choice(v, (10000, len(v))), 1), [2.5, 97.5])
    print(f"{b} vs mixed0.9: n {len(v)}, F {np.median(v):+.3f} [{q[0]:+.3f}, {q[1]:+.3f}], x{np.exp(np.median(v)):.2f}, share helped {np.mean(v > 0):.2f}")
