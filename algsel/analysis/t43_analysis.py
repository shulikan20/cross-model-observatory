"""T43: repairs on induction. T = first step with induction accuracy >= 0.9."""
import json, glob, collections, numpy as np
D = collections.defaultdict(dict)
for f in glob.glob("runs/T43_induction_repair/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; t = next((max(l["step"], 25) for l in r["log"] if l["accI"] >= .9), None); D[c["arm"], c["opt"], c["lr"]][c["init_seed"]] = (t or c["steps"], t is None)
S = range(19200, 19220); B = np.random.default_rng(0).integers(0, 20, (10000, 20)); T = lambda *k: np.array([D[k][s][0] for s in S], float)
def show(x, y): v = np.log(x / y); q = np.percentile(np.median(v[B], 1), [2.5, 97.5]); return f"F {np.median(v):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}] x{np.exp(np.median(v)):.2f}, faster {np.mean(v > 0):.2f}"
for o, L in (("adam", (.0003, .001, .003)), ("sgd", (.03, .1))):
    best = {}
    for a in ("alone", "meanfix", "both"):
        for lr in L: print(o, lr, f"{a:8s} median T {np.median(T(a, o, lr)):.0f}, never {sum(D[a, o, lr][s][1] for s in S)}", "" if a == "alone" else show(T("alone", o, lr), T(a, o, lr)))
        best[a] = min(L, key=lambda lr: np.median(T(a, o, lr)))
    for a in ("meanfix", "both"): print(f"  {o}, best against best: {a} at {best[a]} vs alone at {best['alone']}: {show(T('alone', o, best['alone']), T(a, o, best[a]))}")
