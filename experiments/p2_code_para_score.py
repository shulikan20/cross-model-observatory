"""Score A-para (FINDINGS 2026-12-14 A-para expectations). Usage: python3 experiments/p2_code_para_score.py [RUN]"""
import glob
import json
import os
import sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-code-para"
FAM = {"maxmin": "mm", "mm_fn": "mm", "mm_big": "mm", "opswap": "op", "op_word": "op", "op_noun": "op"}
res = {}
for f in sorted(glob.glob(os.path.join(run, "*.json"))):
    if f.endswith("config.json"):
        continue
    d = json.load(open(f)); m = d["model"]
    ratios, diffs, cs, co = [], [], [], []
    for T in FAM:
        R = [r for r in d["rows"] if r["target"] == T and r["used"]]
        if len(R) < 5:
            print(f"{m:11s} {T:8s} {len(R)} usable, skipped"); continue
        g = lambda s: float(np.median([r[f"{'own' if s == T else s}|0.75|1"] for r in R if f"{'own' if s == T else s}|0.75|1" in r]))
        own = g(T); same = np.mean([g(s) for s in FAM if FAM[s] == FAM[T] and s != T])
        other = np.mean([g(s) for s in FAM if FAM[s] != FAM[T]]); rnd = float(np.median([r["rand|0.75|1"] for r in R]))
        cs += [d["geo"].get(f"0.75|{s}|{T}", np.nan) for s in FAM if FAM[s] == FAM[T] and s != T]
        co += [d["geo"].get(f"0.75|{s}|{T}", np.nan) for s in FAM if FAM[s] != FAM[T]]
        print(f"{m:11s} {T:8s} n={len(R):2d} own {own:+.2f} same-comp {same:+.2f} other-comp {other:+.2f} rand {rnd:+.2f}")
        if own >= 0.3:
            ratios.append(same / own); diffs.append(same - other)
    res[m] = (np.median(ratios) if ratios else np.nan, np.median(diffs) if diffs else np.nan, len(ratios))
    print(f"{m:11s} same/own median {res[m][0]:.2f}, same-other {res[m][1]:+.2f} over {res[m][2]} targets; cos same {np.nanmean(cs):.2f} other {np.nanmean(co):.2f}")
comp = sum(r[0] >= 0.5 and r[1] >= 0.2 for r in res.values()); word = sum(r[0] <= 0.25 or r[1] < 0.1 for r in res.values())
print(f"P1 computation/semantic pattern in {comp}/{len(res)} models; P2 surface-wording pattern in {word}/{len(res)}")
