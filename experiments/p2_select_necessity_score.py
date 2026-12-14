"""Score SC-3 / H-068 (FINDINGS 2026-12-14 SC-3 expectations).
Per model x rule: R = share of the recipient's own answer. Drop(band) = R_base - R_mean(band);
excess(band) = R_noise(band) - R_mean(band). Gate: R_base >= 0.6 and |R_sham - R_base| <= 0.02 and >= 4 informative items.
Amendments (after the smokes): only items where the ablation sources' preferred answer differs from the recipient's own.
"""
import glob, json, os, sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-select-necessity"
PRIMARY = {"qwen0.5b", "qwen1.5b"}
res = {}
for f in sorted(glob.glob(os.path.join(run, "*.json"))):
    if f.endswith("config.json"):
        continue
    d = json.load(open(f)); B = [b for b in d["bands"] if b != "all"]
    for rule in sorted({r["rule"] for r in d["rows"]}):
        A = [r for r in d["rows"] if r["rule"] == rule]
        # amendment: only items whose own answer differs from the no-rule default answer
        # amendment 2: informative = the ablation sources' (mean) preferred answer is not the recipient's own
        src = lambda r: np.mean([r[k] for k in r if k.startswith("src")], 0)
        R = [r for r in A if int(np.argmax(src(r))) != 0]
        if not R:
            print(f"\n== {d['model']} {rule}: no informative items ({len(A)} total)"); continue
        M = lambda k: float(np.mean([r[k][0] for r in R]))
        base, sham = M("base"), M("sham")
        gate = base >= 0.6 and abs(sham - base) <= 0.02 and len(R) >= 4
        print(f"\n== {d['model']} {rule} informative n={len(R)}/{len(A)} R base {base:.2f} sham {sham:.2f} -> {'eligible' if gate else 'not eligible'}")
        cell = {}
        for comp in ("attn", "mlp"):
            dr = {b: base - M(f"{comp}|mean|{b}") for b in B + ["all"]}
            ex = {b: M(f"{comp}|noise|{b}") - M(f"{comp}|mean|{b}") for b in B + ["all"]}
            print(f"   {comp:4s} drop " + " ".join(f"{b}:{dr[b]:+.2f}" for b in B + ["all"]))
            print(f"   {comp:4s} exc  " + " ".join(f"{b}:{ex[b]:+.2f}" for b in B + ["all"]))
            cell[comp] = (dr, ex)
        if gate:
            res[(d["model"], rule)] = cell

print("\n== H-068 (primary models: Qwen-0.5B, Qwen-1.5B)")
p1 = p2 = p3 = 0; n = 0; kill = True
for (m, rule), c in res.items():
    if m not in PRIMARY:
        continue
    n += 1
    (da, ea), (dm, em) = c["attn"], c["mlp"]
    ok1 = da["b4"] >= 0.25 and ea["b4"] >= 0.15
    ok2 = dm["b6"] >= 0.25 and em["b6"] >= 0.15
    ok3 = da["b4"] > max(da[b] for b in ("b0", "b1", "b2"))
    anyb = any(c[k][0][b] >= 0.15 and c[k][1][b] >= 0.15 for k in ("attn", "mlp") for b in c[k][0] if b != "all")
    kill = kill and not anyb
    p1 += ok1; p2 += ok2; p3 += ok3
    print(f"   {m} {rule}: P1 attn b4 {ok1}  P2 mlp b6 {ok2}  P3 b4 > b0-b2 {ok3}  any necessary band {anyb}")
print(f"   eligible primary cells {n}: P1 {p1}/{n}  P2 {p2}/{n}  P3 {p3}/{n}; kill (no band necessary anywhere) {kill and n > 0}")
