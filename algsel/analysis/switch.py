"""P4 switch analysis: parity learning time measured from the switch (accA0 >= 0.9), and gradient-signal ratios."""
import json, glob, sys, collections, numpy as np
name = sys.argv[1] if len(sys.argv) > 1 else "P4_switch"
D = collections.defaultdict(list); G = collections.defaultdict(list)
for f in glob.glob(f"runs/{name}/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; k = (c["pre"] or {"steps": 0})["steps"]
    T = next((l["step"] for l in r["log"] if l["step"] >= k and l["accA0"] >= 0.9), float("inf")) - k
    cB = next(l["cB"] for l in r["log"] if l["step"] >= k)   # cue residual at switch
    D[(c["arch"], c["cond"], k)].append((c["init_seed"], T, cB))
    for d in r["gdiag"]:
        if d["step"] == k: G[(c["arch"], c["cond"], k)].append((d["gS_mixed"] / d["gN_mixed"], d["gS_A"] / d["gN_A"]))
for key in sorted(D):
    v = sorted(D[key]); T = np.array([t for _, t, _ in v])
    g = np.array(G[key]) if G[key] else np.full((1, 2), np.nan)
    print(f"{key[0]:8s} post={key[1]:5s} k={key[2]:<5} T_from_switch median {np.median(T):7.0f}  IQR [{np.percentile(T,25):.0f},{np.percentile(T,75):.0f}]"
          f"  cue residual at switch {np.median([c for *_, c in v]):.3f} | grad S/N at switch: mixed {np.median(g[:,0]):.2f}  A {np.median(g[:,1]):.2f}")
