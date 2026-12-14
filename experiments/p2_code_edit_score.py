"""Score A-edit (FINDINGS 2026-12-14 expectations): text-edit index TE and computation check C, f 0.75, primary alpha 1."""
import glob
import json
import os
import sys

import numpy as np

run = sys.argv[1]; AL = sys.argv[2] if len(sys.argv) > 2 else "1"; F = "0.75"
EDIT = {"ordswap": "move", "ordvar": "var", "tens": "var", "tenmove": "move", "sqswap": "move", "sqvar": "var"}
COMP = {"ordswap": "ord", "ordvar": "ord", "tens": "ten", "tenmove": "ten"}
te_models, c_models, n_eval = [], [], 0
for p in sorted(glob.glob(os.path.join(run, "*.json"))):
    d = json.load(open(p)); m = d["model"]
    rows = [r for r in d["rows"] if r.get("used")]
    E = {}
    print(f"== {m} (alpha {AL})")
    for T in COMP:
        R = [r for r in rows if r["target"] == T]
        own = float(np.median([r[f"own|{F}|{AL}"] for r in R])) if R else float("nan")
        ok = len(R) >= 5 and own >= 0.5
        cells = {s: float(np.median([r[f"{s}|{F}|{AL}"] for r in R])) for s in EDIT if s != T and R and f"{s}|{F}|{AL}" in R[0]}
        cells.update({s: float(np.median([r[f"{s}|{F}|{AL}"] for r in R])) for s in ("opswap", "pk5", "rand") if R})
        print(f"  {T:8s} n {len(R):2d} own {own:5.2f} {'ok ' if ok else 'EXCL'} | " + " ".join(f"{s} {v:5.2f}" for s, v in cells.items()))
        if ok:
            E[T] = cells
    te = [E[T][S] - E[T2][S] for S in ("sqswap", "sqvar") for T in E for T2 in E
          if COMP[T] == COMP[T2] and EDIT[T] == EDIT[S] and EDIT[T2] != EDIT[S]]
    cc = [E[T][T2] for T in E for T2 in COMP if T2 != T and COMP[T2] == COMP[T] and T2 in E[T]]
    if te or cc:
        n_eval += 1
        TE = float(np.mean(te)) if te else float("nan"); C = float(np.mean(cc)) if cc else float("nan")
        print(f"  TE (same-edit minus other-edit, sq sources) {TE:.2f} over {len(te)}; C (same computation, other edit) {C:.2f} over {len(cc)}")
        if te and TE >= 0.25:
            te_models.append(m)
        if cc and C >= 0.5 and (not te or abs(TE) < 0.15):
            c_models.append(m)
print(f"evaluable models {n_eval}; text-edit account (TE >= 0.25): {te_models}; computation account (C >= 0.5, |TE| < 0.15): {c_models}")
