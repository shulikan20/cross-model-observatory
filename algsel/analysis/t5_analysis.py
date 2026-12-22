"""T5: time to learn induction (90%) after output-scale manipulations, Adam vs SGD; paired by initialisation."""
import json, glob, collections, numpy as np
INF = float("inf"); rng = np.random.default_rng(0)
import sys
RUN = sys.argv[1] if len(sys.argv) > 1 else "T5_tf_scale"; KEY = "accP" if ("lookup" in RUN or "to_P" in RUN) else "accI"
def first(L, k=None, t=0.9):
    k = k or KEY
    return next((l["step"] for l in L if l.get(k, 0) >= t), INF)
D = collections.defaultdict(dict); N = collections.defaultdict(list)
for f in glob.glob(f"runs/{RUN}/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; D[(c["opt"], c["arm"])][c["init_seed"]] = first(r["log"]); N[(c["opt"], c["arm"])].append(r["norms"])
for opt in ("adam", "sgd"):
    base = D[(opt, "scratch")]
    print(f"{opt}: scratch median T_I {np.median(list(base.values())):.0f}")
    for arm in [a for a in ("preP", "preP_resetout", "preI", "preI_reset", "preI_reset_rescaled", "preR_sham", "scale2", "scale4", "scale8") if (opt, a) in D]:
        lr = [np.log(D[(opt, arm)][s] / base[s]) for s in base if s in D[(opt, arm)] and np.isfinite(D[(opt, arm)][s]) and np.isfinite(base[s])]
        b = [np.median(rng.choice(lr, len(lr))) for _ in range(10000)]
        nm = N[(opt, arm)]; sw = np.median([n.get("switch", n["init"]) for n in nm]) / np.median([n["init"] for n in nm])
        if arm == "preI_reset_rescaled":
            q = [np.log(D[(opt, arm)][s] / D[(opt, "preI_reset")][s]) for s in base if np.isfinite(D[(opt, arm)].get(s, INF)) and np.isfinite(D[(opt, "preI_reset")].get(s, INF))]
            qb = [np.median(rng.choice(q, len(q))) for _ in range(10000)]
            print(f"  >> scale effect, rescaled vs reset (same body): {np.exp(np.median(q)):.2f} [{np.exp(np.percentile(qb,2.5)):.2f},{np.exp(np.percentile(qb,97.5)):.2f}]")
        print(f"  {arm:14s} speed ratio T/T_scratch {np.exp(np.median(lr)):.2f} [{np.exp(np.percentile(b,2.5)):.2f},{np.exp(np.percentile(b,97.5)):.2f}] n={len(lr)} | out-norm at switch / init {sw:.2f}")
