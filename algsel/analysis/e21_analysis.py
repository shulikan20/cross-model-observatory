"""E21 (docs/04t_protocol_E21.md)."""
import json, glob, numpy as np
T = {}
for f in glob.glob("runs/E21_four_bits/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; T[c["arm"], c["lr"], c["init_seed"]] = next((max(l["step"], 25) for l in r["log"] if l["accA0"] >= .9), c["steps"])
S = range(20300, 20330); assert len(T) == 90; B = np.random.default_rng(0).integers(0, 30, (10000, 30))
V = {k: np.array([T[(*k, s)] for s in S]) for k in (("both", .01), ("zero-out", .003), ("zero-out", .0015))}
for k, v in V.items(): print(k, f"median T {np.median(v):.0f}, never {(v == 10000).sum()}/30")
for p, lr in (("P1", .003), ("P2", .0015)):
    d = np.log(V["zero-out", lr] / V["both", .01]); q = np.percentile(np.median(d[B], 1), [2.5, 97.5])
    print(f"{p} both vs zero-out at {lr}: {np.median(d):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}] x{np.exp(np.median(d)):.2f} [{np.exp(q[0]):.2f}, {np.exp(q[1]):.2f}], faster {(d > 0).sum()}/30: {'MET' if q[0] > 0 else 'NOT MET'}")
