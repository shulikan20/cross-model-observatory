"""Score the competition runs (written before looking at results). Merges runs/p2-compete and runs/p2-compete-mac.
Per family x self/cross x depth: median E per condition; additive/random conditions only over cells with answer-mass
drop dm <= 1 nat (fraction damaged reported). P1-P4 from FINDINGS 2026-12-13 expectations."""
import glob, json, sys
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr

runs = sys.argv[1:] or ["runs/p2-compete", "runs/p2-compete-mac"]
V, DM, COS = defaultdict(list), defaultdict(list), defaultdict(list)
for r_ in runs:
    for path in glob.glob(r_ + "/B_*.json"):
        d = json.load(open(path)); B = d["B"]
        for row in d["rows"]:
            if not row.get("used"):
                continue
            fam = row["key"].split("/")[0]
            for cell, c in row["cells"].items():
                A, f = cell.split("|"); kind = "self" if A == B else "cross"
                for k, v in c.items():
                    if k.endswith("_dm") or k in ("cos", "ratio"):
                        continue
                    dm = c.get(k + "_dm", 0.0)
                    V[(fam, kind, f, k)].append(v); DM[(fam, kind, f, k)].append(dm)
                if kind == "cross":
                    COS[(fam, f)].append((c["cos"], c["rep_all"]))
                V[(fam, kind, f, "cos")].append(c["cos"]); V[(fam, kind, f, "ratio")].append(c["ratio"])
                DM[(fam, kind, f, "cos")].append(0); DM[(fam, kind, f, "ratio")].append(0)
med = {}
print(f"{'family':9s} {'kind':5s} {'f':5s} {'measure':14s} {'median':>7s} {'dmg%':>5s} n")
for key in sorted(V):
    v, dm = np.array(V[key]), np.array(DM[key])
    ok = dm <= 1.0
    med[key] = float(np.median(v[ok])) if ok.any() else float("nan")
    print(f"{key[0]:9s} {key[1]:5s} {key[2]:5s} {key[3]:14s} {med[key]:+7.3f} {100 * (1 - ok.mean()):5.0f} {len(v)}")
g = lambda *k: med.get(k, float("nan"))
print("\nP1 classify1 f0.25: rep_diff self/cross", round(g("classify1", "self", "0.25", "rep_diff"), 3), round(g("classify1", "cross", "0.25", "rep_diff"), 3),
      "(<=0.2); rep_rest_q1 self/cross", round(g("classify1", "self", "0.25", "rep_rest_q1"), 3), round(g("classify1", "cross", "0.25", "rep_rest_q1"), 3), "(>=0.8)")
for f in ("0.25", "0.5"):
    print(f"P1 operator self f{f}: rep_diff {g('operator','self',f,'rep_diff'):.3f} (>=0.3) rep_rest_q1 {g('operator','self',f,'rep_rest_q1'):.3f} (<=0.8) rep_all {g('operator','self',f,'rep_all'):.3f} (<=0.2)")
    print(f"P2 f{f}: operator cross-self rep_all {g('operator','cross',f,'rep_all') - g('operator','self',f,'rep_all'):+.3f} (>=0.15); classify1 cross rep_all {g('classify1','cross',f,'rep_all'):.3f} (<=0.3)")
for (fam, f), xs in sorted(COS.items()):
    x = np.array(xs); rho = spearmanr(x[:, 0], x[:, 1]).correlation
    print(f"P3 {fam} f{f}: Spearman(rep_all, cos) over cross cells {rho:+.2f} (<=-0.3) n={len(x)}")
for fam in ("operator", "classify1"):
    for f in ("0.25", "0.5"):
        print(f"P4 {fam} f{f}: rnd_a1 |E-1| self {abs(g(fam,'self',f,'rnd_a1') - 1):.3f} cross {abs(g(fam,'cross',f,'rnd_a1') - 1):.3f} (<=0.2)")
