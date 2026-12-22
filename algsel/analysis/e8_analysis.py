"""Pre-registered E8 analysis (docs/04i_protocol_E8.md)."""
import json, glob, collections, numpy as np
INF = float("inf"); rng = np.random.default_rng(0)
def first(L, k, t=0.9): return next((l["step"] for l in L if l.get(k, 0) >= t), INF)
T = collections.defaultdict(dict)
for f in glob.glob("runs/E8_tf_binary_facilitation/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; T[(c["arm"], c["K"], c["cond"])][c["init_seed"]] = first(r["log"], "acc" + c["cond"])
def F(arm, K):
    P, M = T[(arm, K, "P")], T[(arm, K, "mixed")]
    return {s: np.log(M[s] / P[s]) for s in P if s in M and np.isfinite(M[s]) and np.isfinite(P[s])}
def boot(v, nb=10000):
    v = np.asarray(v); return float(np.median(v)), *np.percentile([np.median(rng.choice(v, len(v))) for _ in range(nb)], [2.5, 97.5]).tolist()
p1 = []; p2 = []; fz = []; dz = []
for K in (12, 20, 28):
    fs, fa, ff = F("sgd", K), F("adam", K), F("sgd_frozen", K)
    b1 = boot(list(fs.values())); d = [fa[s] - fs[s] for s in fs if s in fa]; b2 = boot(d); bf = boot(list(ff.values()))
    p1.append(b1[2] < 0); p2.append(b2[1] > 0); fz += list(ff.values()); dz += [ff[s] - fs[s] for s in fs if s in ff]
    nP = {a: np.median(list(T[(a, K, "P")].values())) for a in ("sgd", "sgd_frozen", "adam")}
    print(f"K={K}: F sgd {b1[0]:+.3f} [{b1[1]:+.3f},{b1[2]:+.3f}] n={len(fs)} | F adam {np.median(list(fa.values())):+.3f} | adam-sgd {b2[0]:+.3f} [{b2[1]:+.3f},{b2[2]:+.3f}] | F frozen {bf[0]:+.3f} [{bf[1]:+.3f},{bf[2]:+.3f}] | median T_P sgd/frozen/adam {nP['sgd']:.0f}/{nP['sgd_frozen']:.0f}/{nP['adam']:.0f}")
bz = boot(fz); bd = boot(dz)
print(f"\nP1 SGD facilitation in all K: {all(p1)} ({sum(p1)}/3)")
print(f"P2 optimiser dependence in all K: {all(p2)} ({sum(p2)}/3)")
print(f"P3 frozen readout: F frozen pooled {bz[0]:+.3f} [{bz[1]:+.3f},{bz[2]:+.3f}]; frozen - trainable {bd[0]:+.3f} [{bd[1]:+.3f},{bd[2]:+.3f}] -> {'supported' if bz[2] < 0 and bd[1] > 0 else 'not supported'}")
print("E8 decision:", "CONFIRMED" if all(p1) and all(p2) else "FALSIFIED" if sum(p1) <= 1 else "PARTIAL")
