"""T8b: time to 90% for P alone vs mixed, with trainable vs frozen readout (SGD, binary)."""
import json, glob, collections, numpy as np
INF = float("inf"); rng = np.random.default_rng(0)
def first(L, k, t=0.9): return next((l["step"] for l in L if l.get(k, 0) >= t), INF)
D = collections.defaultdict(dict)
for f in glob.glob("runs/T8b_tf_binary_race_freeze/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; D[(c["freeze_out"], c["cond"])][c["init_seed"]] = first(r["log"], "acc" + c["cond"])
for fz in (False, True):
    P, M = D[(fz, "P")], D[(fz, "mixed")]
    v = [np.log(M[s] / P[s]) for s in P if s in M and np.isfinite(M[s]) and np.isfinite(P[s])]
    b = [np.median(rng.choice(v, len(v))) for _ in range(10000)]
    print(f"freeze_out={fz}: median T_P {np.median(list(P.values())):.0f}  T_mix {np.median(list(M.values())):.0f} | log(T_mix/T_P) {np.median(v):+.3f} [{np.percentile(b,2.5):+.3f},{np.percentile(b,97.5):+.3f}] n={len(v)}")
