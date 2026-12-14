"""Score A-neg (FINDINGS 2026-12-14 A-neg expectations)."""
import glob
import json
import os
import sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-code-neg"
POS, NEG = ["maxmin", "mm_fn", "mm_big"], ["mm_not", "mm_notmin"]
for f in sorted(glob.glob(os.path.join(run, "*.json"))):
    if f.endswith("config.json"):
        continue
    d = json.load(open(f)); m = d["model"]
    allrows = d["rows"]
    fol = {t: (sum(r["used"] for r in allrows if r["target"] == t), sum(r["target"] == t for r in allrows)) for t in POS + NEG}
    print(m, "followed (used/total):", " ".join(f"{t} {a}/{b}" for t, (a, b) in fol.items()))
    eligible = [t for t in NEG if fol[t][1] and fol[t][0] / fol[t][1] >= 0.5]
    g = lambda T, s: float(np.median([r[f"{'own' if s == T else s}|0.75|1"] for r in allrows if r["target"] == T and r["used"]]))
    ratios, coss = [], []
    for s in eligible:
        for T in POS:
            if sum(r["used"] for r in allrows if r["target"] == T) >= 5:
                own = g(T, T); e = g(T, s); c = d["geo"].get(f"0.75|{s}|{T}", np.nan)
                ratios.append(e / own); coss.append(c)
                print(f"   {s:9s} -> {T:7s} E {e:+.2f} (own {own:+.2f}, opswap {g(T, 'opswap'):+.2f}) cos {c:+.2f}")
        for T in NEG:
            if T != s and T in eligible:
                print(f"   {s:9s} -> {T:9s} E {g(T, s):+.2f} (own {g(T, T):+.2f})")
    for T in eligible:
        for s in POS:
            print(f"   {s:9s} -> {T:9s} E {g(T, s):+.2f} (own {g(T, T):+.2f})")
    if not eligible:
        print("   no eligible negated rule (N0 not met)"); continue
    r, c = np.median(ratios), np.nanmean(coss)
    v = "N1 computation" if r >= 0.5 and c > 0.3 else ("N2 concept word" if r <= 0 or c < 0 else "intermediate")
    print(f"   median ratio {r:+.2f}, mean cos {c:+.2f} -> {v}")
