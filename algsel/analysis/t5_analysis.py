"""T5: time to learn induction (90%) after output-scale manipulations, Adam vs SGD; paired by initialisation."""
import json, glob, collections, numpy as np
INF = float("inf"); rng = np.random.default_rng(0)
def first(L, k="accI", t=0.9): return next((l["step"] for l in L if l.get(k, 0) >= t), INF)
D = collections.defaultdict(dict); N = collections.defaultdict(list)
for f in glob.glob("runs/T5_tf_scale/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; D[(c["opt"], c["arm"])][c["init_seed"]] = first(r["log"]); N[(c["opt"], c["arm"])].append(r["norms"])
for opt in ("adam", "sgd"):
    base = D[(opt, "scratch")]
    print(f"{opt}: scratch median T_I {np.median(list(base.values())):.0f}")
    for arm in ("preP", "preP_resetout", "preR_sham", "scale2", "scale4", "scale8"):
        lr = [np.log(D[(opt, arm)][s] / base[s]) for s in base if s in D[(opt, arm)] and np.isfinite(D[(opt, arm)][s]) and np.isfinite(base[s])]
        b = [np.median(rng.choice(lr, len(lr))) for _ in range(10000)]
        nm = N[(opt, arm)]; sw = np.median([n.get("switch", n["init"]) for n in nm]) / np.median([n["init"] for n in nm])
        print(f"  {arm:14s} speed ratio T/T_scratch {np.exp(np.median(lr)):.2f} [{np.exp(np.percentile(b,2.5)):.2f},{np.exp(np.percentile(b,97.5)):.2f}] n={len(lr)} | out-norm at switch / init {sw:.2f}")
