"""T35: fix vs alone on the moving-window-sum task, per optimiser, paired by initialisation."""
import json, glob, collections, sys, numpy as np
D = collections.defaultdict(dict); RUN = sys.argv[1] if len(sys.argv) > 1 else "T35_mws"
for f in glob.glob(f"runs/{RUN}/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; t = next((l["step"] for l in r["log"] if l["acc"] >= .9), None)
    D[f"{c['opt']} {c['lr']:g}", c["arm"]][c["init_seed"]] = (t or c["steps"], t is None, max(l["cos"] for l in r["log"]), max(l["common"] for l in r["log"]), max(l["acc"] for l in r["log"]))
ARMS = sorted({a for _, a in D} - {"alone"})
for o, FIX in [(o, a) for o in sorted({o for o, _ in D}) for a in ARMS]:
    S = sorted(set(D[o, "alone"]) & set(D[o, FIX]))
    if not S: continue
    X = np.random.default_rng(0).integers(0, len(S), (10000, len(S)))
    for a in ("alone", FIX):
        q = np.array([D[o, a][s] for s in S], float); print(f"{o:12s}{a:6s} n {len(S)} median T {np.median(q[:,0]):.0f}, never {int(q[:,1].sum())}, peak similarity {np.median(q[:,2]):.2f}, peak common {np.median(q[:,3]):.0f}, best acc {np.median(q[:,4]):.2f}")
    v = np.log([D[o, "alone"][s][0] / D[o, FIX][s][0] for s in S]); b = np.percentile(np.median(v[X], 1), [2.5, 97.5])
    print(f"  F {np.median(v):+.2f} [{b[0]:+.2f}, {b[1]:+.2f}] x{np.exp(np.median(v)):.2f}, helped {np.mean(v > 0):.2f}")
