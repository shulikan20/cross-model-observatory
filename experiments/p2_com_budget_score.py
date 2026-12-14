"""Score COM-1 (FINDINGS 2026-12-14 COM-1 expectations)."""
import glob
import json
import os
import sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-com-budget"
for f in sorted(glob.glob(os.path.join(run, "*.json"))):
    if f.endswith("config.json"):
        continue
    d = json.load(open(f)); m = d["model"]; R = d["rows"]
    gold = {"colour": "c", "material": "m"}
    acc = lambda ch, att: float(np.mean([r[f"{ch}|{att}"] == r[gold[att]] for r in R]))
    chans = sorted({k.split("|")[0] for k in R[0] if "|" in k and not k.startswith("wronggold")})
    t2 = {a: acc("text2", a) for a in gold}
    info = lambda ch: float(np.mean([(acc(ch, a) - 0.125) / max(t2[a] - 0.125, 1e-6) for a in gold]))
    print(f"{m}: text2 acc colour {t2['colour']:.2f} material {t2['material']:.2f}")
    for ch in chans:
        print(f"   {ch:22s} colour {acc(ch, 'colour'):.2f} material {acc(ch, 'material'):.2f} info {info(ch):+.2f}")
    for ch in [c for c in chans if c.startswith("lat_wrong")]:
        hit = np.mean([r[f"{ch}|{a}"] == r[f"wronggold|{a}"] for r in R for a in gold])
        print(f"   {ch}: follows the WRONG sentence's attributes {hit:.2f}")
    fr = sorted({c.split("@")[1] for c in chans if "@" in c})
    best = max(fr, key=lambda x: info(f"lat_self@{x}"))
    t1 = max(info("text1c"), info("text1m")); slf = info(f"lat_self@{best}")
    crs = [info(c) for c in chans if c.startswith("lat_cross") and c.endswith(best)]
    ctrl = max(info(f"lat_noise@{best}"), info(f"lat_wrong@{best}"))
    K0 = min(t2.values()) >= 0.6 and abs(info("none")) < 0.2
    print(f"   K0 task works: {'met' if K0 else 'not met'}; best f {best}: self info {slf:+.2f} vs best text1 {t1:+.2f};"
          f" K1 (self >= 0.6 and > text1 + 0.1) {'met' if slf >= 0.6 and slf > t1 + 0.1 else 'not met'};"
          f" K2 cross mean {np.mean(crs):+.2f} (>= 0.8 self: {'met' if np.mean(crs) >= 0.8 * slf else 'not met'}); controls max {ctrl:+.2f}")
