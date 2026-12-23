"""T50: time to learn counted from the switch at step 1000, over initialisations whose plain network has not learned by then (all late arms are identical to it until the switch)."""
import json, glob, numpy as np
D = {}
for f in glob.glob("runs/T50_late/raw/*.json"):
    r = json.load(open(f)); D[r["cfg"]["arm"], r["cfg"]["init_seed"]] = r
A = ("alone", "meanfix", "meanfix_late", "meangrad_late", "scalefix_late"); assert len(D) == 150
def t(r, lo=0): return next((max(l["step"], lo + 25) for l in r["log"] if l["step"] >= lo and l["accA0"] >= .9), r["cfg"]["steps"])
S = [s for s in range(20000, 20030) if t(D["alone", s]) > 1000]; n = len(S); print(f"{n} of 30 initialisations kept")
B = np.random.default_rng(0).integers(0, n, (10000, n))
def ci(v): v = np.asarray(v); q = np.percentile(np.median(v[B], 1), [2.5, 97.5]); return f"{np.median(v):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}] x{np.exp(np.median(v)):.2f}"
at = lambda r, step, k: [l for l in r["log"] if l["step"] <= step][-1][k]
L = {a: np.log([t(D[a, s]) if a == "meanfix" else t(D[a, s], 1000) - 1000 for s in S]) for a in A}
for a in A: print(f"{a:14s} steps needed (from its start or from the switch): median {np.exp(np.median(L[a])):.0f}, never {sum(D[a, s]['log'][-1]['step'] >= 10000 for s in S)}; length growth at 1000 {np.median([at(D[a, s], 1000, 'g_len') / D[a, s]['log'][0]['g_len'] for s in S]):.2f}, at 1200 {np.median([at(D[a, s], 1200, 'g_len') / D[a, s]['log'][0]['g_len'] for s in S]):.2f}")
print("P1 log(meanfix_late / meanfix from the start):", ci(L["meanfix_late"] - L["meanfix"]))
print("P2 log(meangrad_late / meanfix_late):         ", ci(L["meangrad_late"] - L["meanfix_late"]))
for a in A[2:]: print(f"alone / {a}:", ci(L["alone"] - L[a]))
