"""Score Dyn-5 / H-061 (FINDINGS 2026-12-14 pre-registration)."""
import glob
import json
import os
import sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-dyn-distance"
sm = lambda v: np.exp(np.array(v) - max(v)) / np.exp(np.array(v) - max(v)).sum()
cells, models_with = [], set()
for f in sorted(glob.glob(os.path.join(run, "*.json"))):
    if f.endswith("config.json"):
        continue
    d = json.load(open(f)); m = d["model"]
    for pair in sorted({r["pair"] for r in d["rows"]}):
        R = [r for r in d["rows"] if r["pair"] == pair]
        cap = {c: float(np.median([sm(r[c])[2:].sum() for r in R])) for c in ["Tonly", "ST_0", "TS_0", "TS_1", "TS_2"]}
        tsh = float(np.median([sm(r["Tonly"])[:2].sum() for r in R]))
        elig = tsh >= 0.6; capcell = elig and cap["TS_0"] >= cap["Tonly"] + 0.2
        print(f"{m:11s} {pair:22s} T-only T share {tsh:.2f} | capture Tonly {cap['Tonly']:.2f} ST_0 {cap['ST_0']:.2f} "
              f"TS_0 {cap['TS_0']:.2f} TS_1 {cap['TS_1']:.2f} TS_2 {cap['TS_2']:.2f}" + ("  [capture cell]" if capcell else ("" if elig else "  [not eligible]")))
        if capcell:
            models_with.add(m)
            cells.append((m, pair, cap["ST_0"] <= cap["Tonly"] + 0.1, cap["TS_2"] < cap["TS_0"] - 0.15))
n = len(cells); c1 = sum(c[2] for c in cells); c2 = sum(c[3] for c in cells)
print(f"capture cells {n} in {len(models_with)} models; C1 (T adjacent removes capture) {c1}/{n}; C2 (distance lowers capture) {c2}/{n}")
ok = len(models_with) >= 3 and n and c1 >= 0.75 * n and c2 >= 0.75 * n
kill = n and (n - c1) >= 0.5 * n
print("H-061:", "confirmed" if ok else ("killed (capture persists with T adjacent)" if kill else ("inconclusive (< 3 models with capture)" if len(models_with) < 3 else "not confirmed")))
