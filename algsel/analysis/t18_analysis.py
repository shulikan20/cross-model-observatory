"""T18/T18m/E11: paired log ratios of parity learning times. Usage: t18_analysis.py RUN [RUN ...]"""
import json, glob, collections, sys, numpy as np
D = collections.defaultdict(dict); T = {}
def t90(r): return next((l["step"] for l in r["log"] if l["accA0"] >= 0.9), r["cfg"]["steps"])
for n in sys.argv[1:]:
    for f in glob.glob(f"runs/{n}/raw/*.json"):
        r = json.load(open(f)); c = r["cfg"]; D[n, c["opt"], c["arm"]][c["init_seed"]] = t90(r)
if ("T18_nocue_tf", "sgd", "nocue") in D:   # E9 supplies the other two arms for the same initialisations
    E = json.load(open("runs/E9_times_mac.json"))
    for arm in ("A", "mixed"): D["T18_nocue_tf", "sgd", arm] = {int(k.split("_")[1]): v for k, v in E.items() if k.startswith(arm + "_")}
for n, o in sorted({k[:2] for k in D}):
    for x, y in (("A", "mixed"), ("nocue", "mixed"), ("A", "nocue")):
        P, Q = D[n, o, x], D[n, o, y]; S = sorted(set(P) & set(Q))
        if not S: continue
        v = np.array([np.log(P[s] / Q[s]) for s in S]); b = np.percentile(np.median(np.random.default_rng(0).choice(v, (10000, len(v))), 1), [2.5, 97.5])
        print(f"{n} {o}: log(T_{x}/T_{y}) {np.median(v):+.3f} [{b[0]:+.3f},{b[1]:+.3f}] = x{np.exp(np.median(v)):.2f}  medians {np.median([P[s] for s in S]):.0f} vs {np.median([Q[s] for s in S]):.0f}  n={len(S)}")
