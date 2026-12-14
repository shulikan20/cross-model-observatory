"""Score Dyn-1 (FINDINGS 2026-12-14 expectations): D1-D4 per model."""
import glob
import json
import os
import sys

import numpy as np

run = sys.argv[1]
MK = ("plain", "corr", "ign", "hear")
D = {"D1": [], "D2a": [], "D2b": [], "D3": [], "D4": [], "D4c": []}
for p in sorted(glob.glob(os.path.join(run, "*.json"))):
    d = json.load(open(p)); m = d["model"]; L = d["L"]
    rows = [r for r in d["rows"] if r.get("used")]
    print(f"== {m} (n {len(rows)})")
    med = {}
    for o in ("XY", "YX"):
        for mk in MK:
            med[f"{o}_{mk}"] = float(np.median([r[f"E|{o}_{mk}"] for r in rows]))
        print(f"  {o}: " + " ".join(f"{mk} {med[f'{o}_{mk}']:5.2f}" for mk in MK))
    # second-rule win: XY -> 0, YX -> 1. distance from the second rule:
    dist = {mk: (med[f"XY_{mk}"] + (1 - med[f"YX_{mk}"])) / 2 for mk in MK}
    print("  distance from the second rule (0 = second wins fully): " + " ".join(f"{mk} {v:.2f}" for mk, v in dist.items()))
    if med["XY_plain"] <= 0.35 and med["YX_plain"] >= 0.65:
        D["D1"].append(m)
    if min(dist["corr"], dist["ign"]) <= dist["plain"] - 0.1:
        D["D2a"].append(m)
    if dist["hear"] >= dist["plain"] + 0.15:
        D["D2b"].append(m)
    # D3: final-layer coordinate vs behaviour over conflict items
    es, cs = [], []
    for r in rows:
        for o in ("XY", "YX"):
            for mk in MK:
                es.append(r[f"E|{o}_{mk}"]); cs.append(r[f"coord|{o}_{mk}"][-1])
    rr = float(np.corrcoef(es, cs)[0, 1])
    lay = np.array([[r[f"coord|{o}_{mk}"] for o in ("XY", "YX") for mk in MK] for r in rows])  # items x conds x layers
    prof = np.median(lay, axis=(0, 1))
    print(f"  D3 corr(final-layer coord, E) over conflict items: {rr:.2f}")
    print("  median conflict coord by relative depth: " + " ".join(f"{i / L:.2f}:{prof[i]:.2f}" for i in range(0, L + 1, max(1, L // 8))))
    if rr >= 0.6:
        D["D3"].append(m)
    # D4: reveal curves (XY_plain): word index of the content word = first word where reveal drops below 0.4
    for key, lab in (() if "words|XY_plain" not in rows[0] else (("XY_plain", "D4"), ("XY_corr", "D4c"))):
        ok_all = True
        for rule in sorted({r["rule"] for r in rows}):
            R = [r for r in rows if r["rule"] == rule]
            curves = [r[f"reveal|{key}"] for r in R]; words = R[0][f"words|{key}"]
            mc = np.median(np.array(curves), 0)
            print(f"  reveal {rule} {key}: " + " ".join(f"{w}:{v:.2f}" for w, v in zip(["<none>"] + words, mc)))
            ci = next(i for i, w in enumerate(words) if w in ("smaller", "larger", "*", "+")) + 1
            if lab == "D4":
                ok = mc[:ci].min() >= 0.7 and mc[ci: ci + 2].min() <= 0.4
            else:
                ok = mc[1] <= mc[0] - 0.3
            ok_all &= bool(ok)
        if ok_all:
            D[lab].append(m)
for k, v in D.items():
    print(f"{k}: {v}")
