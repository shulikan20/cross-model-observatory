"""T7: binary-readout transformer; learning time ratios vs scratch per optimiser and target (paired by initialisation)."""
import json, glob, collections, sys, numpy as np
INF = float("inf"); rng = np.random.default_rng(0); RUN = sys.argv[1] if len(sys.argv) > 1 else "T7_tf_binary_scale"
def first(L, k, t=0.9): return next((l["step"] for l in L if l.get(k, 0) >= t), INF)
D = collections.defaultdict(dict)
for f in glob.glob(f"runs/{RUN}/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; D[(c["opt"], c["cond"], c["arm"])][c["init_seed"]] = first(r["log"], "acc" + c["cond"])
for opt in ("sgd", "adam"):
    for cond in ("I", "P"):
        b = D.get((opt, cond, "scratch"))
        if not b: continue
        print(f"{opt} {cond}: scratch median T {np.median(list(b.values())):.0f} (not reached {sum(not np.isfinite(v) for v in b.values())}/10)")
        for arm in ("scale2", "scale4", "scale8", "temp4", "bodyx4", "scale4_ro4", "readoutx4", "readoutx16"):
            a = D.get((opt, cond, arm))
            if not a: continue
            v = [np.log(a[s] / b[s]) for s in b if s in a and np.isfinite(a[s]) and np.isfinite(b[s])]
            bs = [np.median(rng.choice(v, len(v))) for _ in range(10000)]
            print(f"   {arm:7s} T/T_scratch {np.exp(np.median(v)):.2f} [{np.exp(np.percentile(bs,2.5)):.2f},{np.exp(np.percentile(bs,97.5)):.2f}] n={len(v)}")
