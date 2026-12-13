"""Score p2-integration-latent against L1-L4 (FINDINGS 2026-12-13 02:01). T = E(a1) - E(shuffled)."""
import glob
import json
import sys

import numpy as np

Q = {"qwen0.5b", "qwen1.5b", "qwen3b"}
run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-integration-latent"
MAP = sys.argv[2] if len(sys.argv) > 2 else "bank"
rows = []
for p in sorted(glob.glob(f"{run}/B_*.json")):
    R = json.load(open(p)); B = R["B"]
    for r in R["rows"]:
        d = r["own_P"] - r["own_Q"]
        if abs(d) < 0.5:  # B barely distinguishes the twins: E undefined
            continue
        for key, c in r["cells"].items():
            parts = key.split("|"); A, fi = parts[0], parts[1]; f = R["fracs"][int(fi)]
            mk = parts[2] if len(parts) > 2 else "bank"
            if mk != MAP and A != B:
                continue
            E = {k: (v - r["own_Q"]) / d for k, v in c.items() if k != "fidelity"}
            kind = "self" if A == B else ("family" if A in Q and B in Q else "cross")
            rows.append(dict(A=A, B=B, f=f, kind=kind, fid=c["fidelity"], T=E["a1.0"] - E["shuffled"],
                             Th=E.get("a0.5", np.nan) - E["shuffled"], E1=E["a1.0"], Esh=E["shuffled"], En=E["noise"]))
print(f"n cells {len(rows)}")
pairs = {}
for x in rows:
    pairs.setdefault((x["A"], x["B"], x["f"]), []).append(x)
print(f"{'f':>5} {'kind':7} {'T':>6} {'T(a.5)':>7} {'E1':>6} {'Eshuf':>6} {'Enoise':>7} {'fid':>6}  n_pairs")
for f in sorted({x["f"] for x in rows}):
    for kind in ("self", "family", "cross"):
        P = [v for (a, b, ff), v in pairs.items() if ff == f and v[0]["kind"] == kind]
        if not P:
            continue
        m = lambda k: np.mean([np.mean([x[k] for x in v]) for v in P])
        print(f"{f:5.2f} {kind:7} {m('T'):+6.2f} {m('Th'):+7.2f} {m('E1'):+6.2f} {m('Esh'):+6.2f} {m('En'):+7.2f} {m('fid'):6.2f}  {len(P)}")
f9 = max(x["f"] for x in rows)
P = [(v[0]["kind"], np.mean([x["fid"] for x in v]), np.mean([x["T"] for x in v]), a, b)
     for (a, b, ff), v in pairs.items() if ff == f9]
nonself = [p for p in P if p[0] != "self"]
from scipy.stats import spearmanr
rho = spearmanr([p[1] for p in nonself], [p[2] for p in nonself])
print(f"L3 at f={f9}: Spearman(fidelity, T) over {len(nonself)} non-self pairs = {rho.correlation:+.2f} (p={rho.pvalue:.3f})")
for p in sorted(P, key=lambda p: -p[2]):
    print(f"   {p[3]:>10} -> {p[4]:<10} {p[0]:7} fid {p[1]:.2f}  T {p[2]:+.2f}")
