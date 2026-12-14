"""Score Dyn-3 / H-058 (FINDINGS 2026-12-14 Dyn-3 expectations)."""
import glob
import json
import os
import sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-dyn-select"
ELIG = {("qwen1.5b", "maxmin/opswap"), ("smollm1.7b", "maxmin/opswap"), ("smollm1.7b", "opswap/maxmin"), ("olmo1b", "opswap/maxmin")}
sm = lambda v: np.exp(np.array(v) - max(v)) / np.exp(np.array(v) - max(v)).sum()
hits = []
for f in sorted(glob.glob(os.path.join(run, "*.json"))):
    if f.endswith("config.json"):
        continue
    d = json.load(open(f)); m, L = d["model"], d["L"]
    for key, r in d["res"].items():
        own = np.mean([sm(r["report"]["c"])[0], sm(r["report"]["f"])[1]])
        ownS = np.mean([sm(r["report"]["c"])[2:].sum(), sm(r["report"]["f"])[2:].sum()])
        own1 = np.mean([sm(r["report_only"]["c"])[0], sm(r["report_only"]["f"])[1]])
        A = {k: np.array(v) for k, v in r["acc"].items()}
        late = slice(int(0.5 * L), L + 1)
        o1 = float(np.max(A["Tonly->apply"][late] - A["Tonly->floorq"][late]))
        print(f"{m:11s} {key:14s} report: own wording {own:.2f} (alone {own1:.2f}), S wordings {ownS:.2f} | "
              f"late max acc apply {A['apply'][late].max():.2f} floorq {A['floorq'][late].max():.2f} Tonly {A['Tonly'][late].max():.2f} "
              f"Tonly->apply {A['Tonly->apply'][late].max():.2f} Tonly->floorq {A['Tonly->floorq'][late].max():.2f}; O1 gap {o1:+.2f}")
        print(" " * 27 + "Tonly->apply by layer " + " ".join(f"{x:.2f}" for x in A["Tonly->apply"][::max(1, L // 8)]))
        print(" " * 27 + "Tonly->floorq by layer " + " ".join(f"{x:.2f}" for x in A["Tonly->floorq"][::max(1, L // 8)]))
        if (m, key) in ELIG:
            hits.append((m, key, own >= 0.6, o1 >= 0.15))
for h in hits:
    print("eligible", h[0], h[1], "R1", "met" if h[2] else "not met", "O1", "met" if h[3] else "not met")
both = sum(h[2] and h[3] for h in hits)
print(f"H-058: R1 and O1 together in {both}/{len(hits)} eligible cells -> {'supported' if both >= 3 else 'not supported'}"
      f"; alternative (O1 fails) in {sum(not h[3] for h in hits)}/{len(hits)}")
