"""H-054 (pre-registered 2026-12-14): recency + internal tracking, per model with >= 8 usable items."""
import glob
import json
import os
import sys

import numpy as np

MK = ("plain", "corr", "ign", "hear")
for run in sys.argv[1:]:
    ok, elig, prim = [], [], []
    for p in sorted(glob.glob(os.path.join(run, "*.json"))):
        d = json.load(open(p)); m = d["model"]
        rows = [r for r in d["rows"] if r.get("used")]
        if len(rows) < 8:
            print(f"{m:11s} n {len(rows)} (not eligible)"); continue
        elig.append(m)
        xy = float(np.median([r["E|XY_plain"] for r in rows])); yx = float(np.median([r["E|YX_plain"] for r in rows]))
        es = [r[f"E|{o}_{mk}"] for r in rows for o in ("XY", "YX") for mk in MK]
        cs = [r[f"coord|{o}_{mk}"][-1] for r in rows for o in ("XY", "YX") for mk in MK]
        rr = float(np.corrcoef(es, cs)[0, 1])
        good = xy <= 0.35 and yx >= 0.65 and rr >= 0.6
        ok += [m] if good else []; prim += [m] if (xy >= 0.65 and yx <= 0.35) else []
        hear = (float(np.median([r["E|XY_hear"] for r in rows])) + 1 - float(np.median([r["E|YX_hear"] for r in rows]))) / 2
        print(f"{m:11s} n {len(rows):2d} XY_plain {xy:5.2f} YX_plain {yx:5.2f} r {rr:.2f} -> {'PASS' if good else 'fail'}  (hearsay distance {hear:.2f})")
    print(f"{run}: pass {len(ok)}/{len(elig)} eligible; primacy in {prim}")
