"""Score SC-2 / H-067 (FINDINGS 2026-12-14 SC-2 expectations)."""
import glob, json, os, sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-select-compute2"
FAM = {"qwen0.5b": "qwen", "qwen1.5b": "qwen", "qwen3b": "qwen", "smollm360m": "smollm", "smollm1.7b": "smollm",
       "olmo1b": "olmo", "pythia1.4b": "pythia"}
cells = []
for f in sorted(glob.glob(os.path.join(run, "*.json"))):
    if f.endswith("config.json"):
        continue
    d = json.load(open(f)); B = [b for b in d["bands"] if b != "all"]
    for rule in sorted({r["rule"] for r in d["rows"]}):
        R = [r for r in d["rows"] if r["rule"] == rule]
        M = lambda k, j: float(np.mean([r[k][j] for r in R]))
        gate = M("base", 0) >= 0.6 and M("donor", 3) >= 0.6
        print(f"\n== {d['model']} {rule} n={len(R)} base own {M('base', 0):.2f} | donor own {M('donor', 3):.2f} -> {'eligible' if gate else 'not eligible'}")
        for comp in ("attn", "mlp"):
            for ps in ("post", "q"):
                print(f"   {comp:4s} {ps:4s} " + " ".join(f"{b}:{M(f'{comp}|{ps}|{b}', 1):.2f}/{M(f'{comp}|{ps}|{b}', 3):.2f}" for b in B + ["all"]) + "   (F/D)")
        if not gate:
            continue
        rb = next((j for j, b in enumerate(B) if any(M(f"{c}|post|{b}", 1) >= 0.3 and M(f"{c}|post|{b}", 1) > M(f"{c}|post|{b}", 3) for c in ("attn", "mlp"))), None)
        db = next((j for j, b in enumerate(B) if any(M(f"{c}|post|{b}", 3) >= 0.5 for c in ("attn", "mlp"))), None)
        ok = rb is not None and (db is None or rb < db)
        print(f"   rule-only band {B[rb] if rb is not None else None}; result band {B[db] if db is not None else None} -> ordered {ok}")
        cells.append((d["model"], rule, rb is not None, ok))
n = len(cells); fams = {FAM[c[0]] for c in cells}
o = sum(c[3] for c in cells); nr = sum(not c[2] for c in cells)
print(f"\neligible cells {n} in families {sorted(fams)}; ordered (rule-only band before result band) {o}/{n}; no rule-only band {nr}/{n}")
if n:
    print("H-067:", "supported" if len(fams) >= 3 and o >= 0.75 * n else ("killed" if nr >= 0.5 * n else "not supported"))
