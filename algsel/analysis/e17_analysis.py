"""E17 (docs/04p): fix, helper, and helper given fix. Paired by initialisation."""
import json, glob, collections, sys, numpy as np
RUN = sys.argv[1] if len(sys.argv) > 1 else "E17_mediation"; D = collections.defaultdict(dict); miss = collections.Counter()
for f in glob.glob(f"runs/{RUN}/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; t = next((max(l["step"], 50) for l in r["log"] if l["accA0"] >= .9), None)
    miss[c["arm"]] += t is None; D[c["arm"]][c["init_seed"]] = t or c["steps"]
S = sorted(D["alone"]); X = np.random.default_rng(0).integers(0, len(S), (10000, len(S))); L = {a: np.log([D[a][s] for s in S]) for a in D}
def show(n, v):
    b = np.percentile(np.median(v[X], 1), [2.5, 97.5]); print(f"{n:34s} log {np.median(v):+.2f} [{b[0]:+.2f}, {b[1]:+.2f}] x{np.exp(np.median(v)):.2f}, helped {np.mean(v > 0):.2f}")
for a in L: print(f"{a:12s} n {len(D[a])} median T {np.exp(np.median(L[a])):.0f}, never learned {miss[a]}")
show("P1 fix vs alone", L["alone"] - L["fix"])
g0, g1 = L["alone"] - L["helper"], L["fix"] - L["fix-helper"]
show("helper gain, no fix", g0); show("helper gain, with fix", g1); show("P2 difference of the gains", g0 - g1)
print("P2 second part: gain with fix / gain without =", round(float(np.median(g1) / np.median(g0)), 2), "(limit 0.5)")
show("P3 random vs fix-random", L["random"] - L["fix-random"]); show("random vs alone", L["alone"] - L["random"]); show("random vs none, both fixed", L["fix"] - L["fix-random"])
