"""T13: interaction statistic with the original baseline min(T_I, T_P) and the evidence-matched baseline min(T_I, T_Pbag)."""
import json, glob, collections, numpy as np
INF = float("inf"); rng = np.random.default_rng(0)
def first(L, k, t=0.9): return next((l["step"] for l in L if l.get(k, 0) >= t), INF)
T = collections.defaultdict(dict)
for f in glob.glob("runs/T13_tf_competition_corrected/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; T[(c["arm"], c["K"], c["init_seed"])][c["cond"]] = first(r["log"], "acc" + c["cond"])
def boot(v):
    v = np.asarray(v); bs = [np.median(rng.choice(v, len(v))) for _ in range(10000)]
    return f"{np.median(v):+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}] n={len(v)}"
for arm in ("adam", "sgd"):
    old, new = [], []
    for K in (16, 20, 24):
        rows = [T[(arm, K, s)] for s in range(8100, 8110) if len(T[(arm, K, s)]) == 4]
        med = {c: np.median([r[c] for r in rows]) for c in ("I", "P", "Pbag", "mixed")}
        print(f"{arm} K={K}: median T  I {med['I']:.0f}  P {med['P']:.0f}  Pbag {med['Pbag']:.0f}  mixed {med['mixed']:.0f}")
        for r in rows:
            if all(np.isfinite(list(r.values()))):
                old.append(np.log(r["mixed"] / min(r["I"], r["P"]))); new.append(np.log(r["mixed"] / min(r["I"], r["Pbag"])))
    print(f"  {arm}: original statistic log(T_mix/min(T_I,T_P)) {boot(old)}")
    print(f"  {arm}: corrected statistic log(T_mix/min(T_I,T_Pbag)) {boot(new)}\n")
