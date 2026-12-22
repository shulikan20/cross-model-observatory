"""T12: lookup alone (P) vs lookup with the answer planted elsewhere in context (Pbag) vs mixed (answer after trigger)."""
import json, glob, collections, numpy as np
INF = float("inf"); rng = np.random.default_rng(0)
def first(L, k, t=0.9): return next((l["step"] for l in L if l.get(k, 0) >= t), INF)
T = collections.defaultdict(dict)
for f in glob.glob("runs/T12_tf_bag_control/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; T[(c["arm"], c["cond"])][c["init_seed"]] = first(r["log"], "acc" + c["cond"])
def lr(a, b):
    v = [np.log(a[s] / b[s]) for s in b if s in a and np.isfinite(a[s]) and np.isfinite(b[s])]
    bs = [np.median(rng.choice(v, len(v))) for _ in range(10000)]
    return f"{np.median(v):+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}] n={len(v)}"
for arm in ("sgd", "sgd_attn_frozen", "adam"):
    P, B, M = T[(arm, "P")], T[(arm, "Pbag")], T[(arm, "mixed")]
    print(f"{arm:16s} median T  P {np.median(list(P.values())):.0f}  Pbag {np.median(list(B.values())):.0f}  mixed {np.median(list(M.values())):.0f}")
    print(f"   log(T_Pbag/T_P) {lr(B, P)} | log(T_mix/T_P) {lr(M, P)} | log(T_mix/T_Pbag) {lr(M, B)}")
