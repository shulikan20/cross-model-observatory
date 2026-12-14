"""H-051 (pre-registered 2026-12-14): edit-match comparison on TEST twins, alpha 1, f 0.75.
Fixed (model, target) list from the val run: qwen1.5b {ordswap, tens}, qwen3b {ordvar, tens}.
For each target and each OTHER computation X (sq, and ord/ten whichever is not the target's), d = E(X's variant with the
target's edit) - E(X's variant with the other edit). Confirmed if d > 0 in >= 6 of the 8 comparisons and mean d >= 0.2.
Kill: mean d <= 0."""
import json
import os
import sys

import numpy as np

run = sys.argv[1]; AL = "1"; F = "0.75"
FIXED = {"qwen1.5b": ["ordswap", "tens"], "qwen3b": ["ordvar", "tens"]}
EDIT = {"ordswap": "move", "ordvar": "var", "tens": "var", "tenmove": "move", "sqswap": "move", "sqvar": "var"}
FAM = {"ord": ("ordswap", "ordvar"), "ten": ("tenmove", "tens"), "sq": ("sqswap", "sqvar")}  # (move, var)
COMP = {"ordswap": "ord", "ordvar": "ord", "tens": "ten", "tenmove": "ten"}
ds = []
for m, targets in FIXED.items():
    d = json.load(open(os.path.join(run, f"{m}.json")))
    rows = [r for r in d["rows"] if r.get("used")]
    for T in targets:
        R = [r for r in rows if r["target"] == T]
        med = lambda s: float(np.median([r[f"{s}|{F}|{AL}"] for r in R]))
        print(f"{m:9s} {T:8s} n {len(R):2d} own {med('own'):.2f} rand {med('rand'):.2f}")
        for X, (mv, vr) in FAM.items():
            if X == COMP[T]:
                continue
            same, other = (mv, vr) if EDIT[T] == "move" else (vr, mv)
            dd = med(same) - med(other); ds.append(dd)
            print(f"     {X}: same-edit {same} {med(same):5.2f}  other-edit {other} {med(other):5.2f}  d {dd:+.2f}")
ds = np.array(ds)
print(f"d > 0 in {int((ds > 0).sum())}/{len(ds)}; mean d {ds.mean():.2f} -> H-051 {'CONFIRMED' if (ds > 0).sum() >= 6 and ds.mean() >= 0.2 else 'not confirmed'}; kill {'met' if ds.mean() <= 0 else 'not met'}")
