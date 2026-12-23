"""T52: steps from the switch at step 1000, over initialisations that have not learned by then (identical runs until the switch, so the same set for every arm)."""
import json, glob, numpy as np
D = {}
for f in glob.glob("runs/T52_direction/raw/*.json"):
    r = json.load(open(f)); D[r["cfg"]["arm"], r["cfg"]["init_seed"]] = r
A = ("meangrad_late", "gradfwd_late", "gradbwd_late"); assert len(D) == 90
def t(r, lo=0): return next((max(l["step"], lo + 25) for l in r["log"] if l["step"] >= lo and l["accA0"] >= .9), r["cfg"]["steps"])
first = lambda r: next((l["step"] for l in r["log"] if l["accA0"] >= .9), 10000)
S = [s for s in range(20400, 20430) if first(D["meangrad_late", s]) > 1000]; n = len(S); print(f"{n} of 30 initialisations kept")
B = np.random.default_rng(0).integers(0, n, (10000, n)); L = {a: np.log([t(D[a, s], 1000) - 1000 for s in S]) for a in A}
def ci(v): q = np.percentile(np.median(v[B], 1), [2.5, 97.5]); return f"{np.median(v):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}] x{np.exp(np.median(v)):.2f}, positive in {(v > 0).sum()}/{n}"
at = lambda r, step: [l for l in r["log"] if l["step"] <= step][-1]["g_len"] / r["log"][0]["g_len"]
for a in A: print(f"{a:14s} median steps from the switch {np.exp(np.median(L[a])):.0f}, never {sum(t(D[a, s], 1000) == 10000 for s in S)}, length growth at 1000 {np.median([at(D[a, s], 1000) for s in S]):.2f}, at 1400 {np.median([at(D[a, s], 1400) for s in S]):.2f}")
for a in A[1:]: print(f"log(meangrad/{a}):", ci(L["meangrad_late"] - L[a]))
print("prediction, log(gradfwd/gradbwd):", ci(L["gradfwd_late"] - L["gradbwd_late"]))
