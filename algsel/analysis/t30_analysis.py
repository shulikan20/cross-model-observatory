"""T30: speed-up of the parity against 'alone', paired by initialisation."""
import json, glob, collections, sys, numpy as np
RUN = sys.argv[1] if len(sys.argv) > 1 else "T30_unrelated"; D = collections.defaultdict(dict); OPT = sys.argv[2] if len(sys.argv) > 2 else None
for f in glob.glob(f"runs/{RUN}/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]
    if OPT and OPT not in (c["opt"], c.get("task")): continue
    D[c["arm"]][c["init_seed"]] = next((max(l["step"], 50) for l in r["log"] if l["accA0"] >= .9), c["steps"])
S = sorted(D["alone"]); X = np.random.default_rng(0).integers(0, len(S), (10000, len(S))); L = {a: np.log([D[a][s] for s in S]) for a in D}
def show(name, v): b = np.percentile(np.median(v[X], 1), [2.5, 97.5]); print(f"{name:28s} log {np.median(v):+.2f} [{b[0]:+.2f}, {b[1]:+.2f}] x{np.exp(np.median(v)):.2f}, helped {np.mean(v > 0):.2f}")
for a in sorted(L): print(f"{a:12s} n {len(S)} median T {np.exp(np.median(L[a])):.0f}")
for a in sorted(L):
    if a != "alone": show(a + " vs alone", L["alone"] - L[a])
if "aux-random" in L:
    for a in ("aux-cue0.8", "aux-cue1.0"): show(a + " vs aux-random", L["aux-random"] - L[a])
