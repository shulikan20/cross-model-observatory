"""T28: learning time after the switch, paired by initialisation, against the matching scratch arm."""
import json, glob, collections, numpy as np
D = collections.defaultdict(dict); CAP = 10000
for f in glob.glob("runs/T28_carry/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; p = (c.get("pre") or {"steps": 0})["steps"]
    D[c["arm"]][c["init_seed"]] = next((max(l["step"] - p, 50) for l in r["log"] if l["step"] >= p and l["accA0"] >= .9), CAP)
rng = np.random.default_rng(0); S = sorted(D["scratch"]); X = rng.integers(0, len(S), (10000, len(S)))
def show(name, v): b = np.percentile(np.median(v[X], 1), [2.5, 97.5]); print(f"{name:26s} log {np.median(v):+.2f} [{b[0]:+.2f}, {b[1]:+.2f}] x{np.exp(np.median(v)):.2f}")
L = {a: np.log([D[a][s] for s in S]) for a in D}
for a in sorted(L): print(f"{a:15s} n {len(D[a])} median T {np.exp(np.median(L[a])):.0f} at limit {sum(t >= CAP for t in D[a].values())}")
print("-- speed-up vs scratch")
for a in sorted(L):
    if a not in ("scratch", "scratch0"): show(a, L["scratch0" if a in ("cue1200z", "offset") else "scratch"] - L[a])
print("-- cue vs random-label training; loss of help when a part is reset (positive = that part carried help)")
show("cue1200 vs rand1200", L["rand1200"] - L["cue1200"])
for p in ("emb", "block0", "block1", "read"): show("reset " + p, L["cue1200-" + p] - L["cue1200"])
