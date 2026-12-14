"""Score LS-1 / H-062 (FINDINGS 2026-12-14 LS-1 expectations)."""
import glob
import json
import os
import sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-lang-stages"


def sh(v):
    v = np.array(v, float); e = np.exp(v - v.max()); return e / e.sum()


DON = ["same", "fact", "question", "frame", "all"]
verdicts = []
for f in sorted(glob.glob(os.path.join(run, "*.json"))):
    if f.endswith("config.json"):
        continue
    d = json.load(open(f)); m, layers, R = d["model"], d["layers"], d["rows"]
    gate = {r: float(np.mean([sh(x["base"])[2 if r == "en" else 3] for x in R if x["R"] == r])) for r in ("en", "de")}
    print(f"\n== {m} (L={d['L']}) gate: own answer in own language EN {gate['en']:.2f} DE {gate['de']:.2f}")
    rows = [x for x in R if gate[x["R"]] >= 0.5]
    if not rows:
        print("   not eligible"); continue
    ct = lambda s: s[0] + s[1]
    dlang = lambda x, dn: ("de" if x["R"] == "en" else "en") if dn in ("frame", "all") else x["R"]
    lshare = lambda s, lang: s[1] + s[3] if lang == "de" else s[0] + s[2]
    CT, LF = {}, {}
    for l in layers:
        for dn in DON:
            CT[(dn, l)] = float(np.mean([ct(sh(x["patch"][f"{dn}@{l}"])) for x in rows]))
            LF[(dn, l)] = float(np.mean([lshare(sh(x["patch"][f"{dn}@{l}"]), dlang(x, dn)) - lshare(sh(x["base"]), dlang(x, dn)) for x in rows]))
        CT[("sham", l)] = float(np.mean([ct(sh(x["sham"][str(l)])) for x in rows]))
        CT[("noise", l)] = float(np.mean([ct(sh(x["noise"][str(l)])) for x in rows]))
    base = float(np.mean([ct(sh(x["base"])) for x in rows]))
    print(f"   rows {len(rows)}; baseline v1 share {base:.2f}")
    print("   layer  " + "  ".join(f"{k:>9s}" for k in DON + ["sham", "noise"]) + "   | donor-language shift: frame   all")
    for l in layers:
        print(f"   {l:5d}  " + "  ".join(f"{CT[(k, l)]:9.2f}" for k in DON + ["sham", "noise"]) + f"   |  {LF[('frame', l)]:+.2f}  {LF[('all', l)]:+.2f}")
    ls = max(layers, key=lambda l: CT[("same", l)]); top = layers[-1]
    p1 = all(CT[(k, ls)] >= 0.8 * CT[("same", ls)] for k in ("fact", "question"))
    p2 = any(CT[("frame", l)] >= 0.5 * CT[("same", ls)] and LF[("frame", l)] <= 0.2 for l in layers)  # separable expression
    good = [l for l in layers if CT[("same", l)] >= 0.5]
    kill = bool(good) and all(CT[("fact", l)] < 0.5 * CT[("same", l)] and CT[("question", l)] < 0.5 * CT[("same", l)] for l in good)
    ctrl = all(abs(CT[("sham", l)] - base) <= 0.05 and CT[("noise", l)] <= 0.1 for l in layers)
    print(f"   l* = {ls} (same CT {CT[('same', ls)]:.2f}); P1 {p1}; P2 {p2}; kill {kill}; controls ok {ctrl}")
    verdicts.append((m, p1, p2, kill, ctrl))
n = len(verdicts)
print(f"\neligible models {n}; P1 {sum(v[1] for v in verdicts)}/{n}; P2 {sum(v[2] for v in verdicts)}/{n}; kill {sum(v[3] for v in verdicts)}/{n}")
