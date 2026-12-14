"""Score A-swap (FINDINGS 2026-12-14 expectations). Per model, frac, alpha: median E per (source, target); R0-R2 readings."""
import glob
import json
import os
import sys

import numpy as np

from experiments.p2_code_roleswap import NONSWAP, SWAP

run = sys.argv[1]; F = sys.argv[2] if len(sys.argv) > 2 else "0.75"; AL = sys.argv[3] if len(sys.argv) > 3 else "2"
r1_models, kill_models = [], []
for p in sorted(glob.glob(os.path.join(run, "*.json"))):
    d = json.load(open(p)); m = d["model"]
    rows = [r for r in d["rows"] if r.get("used")]
    print(f"== {m} (f {F}, alpha {AL})")
    med = lambda R, k: float(np.median([r[k] for r in R if k in r])) if any(k in r for r in R) else float("nan")
    swap_cells, non_cells = [], []
    for T in SWAP:
        R = [r for r in rows if r["target"] == T]
        if len(R) < 5:
            print(f"  {T:8s} n {len(R)} (too few)"); continue
        own = med(R, f"own|{F}|{AL}")
        if own < 0.5:
            print(f"  {T:8s} n {len(R)} own {own:.2f} (positive control fails; excluded)"); continue
        sw = {s: med(R, f"{s}|{F}|{AL}") for s in SWAP if s != T}
        ns = {s: med(R, f"{s}|{F}|{AL}") for s in NONSWAP}
        swap_cells += list(sw.values()); non_cells.append(np.mean(list(ns.values())))
        print(f"  {T:8s} n {len(R):2d} own {own:5.2f} rand {med(R, f'rand|{F}|{AL}'):5.2f} | swap " +
              " ".join(f"{s} {v:5.2f}" for s, v in sw.items()) + " | non " + " ".join(f"{s} {v:5.2f}" for s, v in ns.items()))
    if swap_cells:
        frac_hi = np.mean([v >= 0.4 for v in swap_cells]); non_mean = float(np.mean(non_cells))
        ok = frac_hi >= 0.5 and non_mean <= 0.15
        print(f"  swap pairs >= 0.4: {frac_hi:.2f} of {len(swap_cells)}; non-swap mean {non_mean:.2f} -> R1 {'met' if ok else 'not met'}")
        if ok:
            r1_models.append(m)
        if np.median(swap_cells) <= 0.15:
            kill_models.append(m)
    g = d["geo"]
    cs = [g[f"{F}|{s}|{t}"] for s in SWAP for t in SWAP if s < t and f"{F}|{s}|{t}" in g]
    cn = [g[f"{F}|{s}|{t}"] for s in NONSWAP for t in SWAP if f"{F}|{s}|{t}" in g]
    print(f"  geometry: cos(code) swap-swap {np.mean(cs):.2f}, nonswap-swap {np.mean(cn):.2f}")
print(f"R1 models: {r1_models} -> {'met' if len(r1_models) >= 2 else 'not met'};  kill models: {kill_models} -> {'met' if len(kill_models) >= 2 else 'not met'}")
