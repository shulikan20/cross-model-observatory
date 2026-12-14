"""H-055 (pre-registered 2026-12-14): hearsay discount grows with size within a family.
discount = mean over the NEW hearsay wordings (rumour, claimed) of dist(form) - dist(plain), where
dist(form) = (median E|XY_form + 1 - median E|YX_form) / 2 (0 = the second rule adopted, 1 = ignored).
Models with >= 8 usable items. Within-family pairs: qwen 0.5<1.5<3 (3 pairs), smollm 360m<1.7b, pythia 410m<1.4b.
Confirmed if >= 4 of the eligible pairs (of 5) are ordered by size AND qwen3b - qwen0.5b >= 0.15. Kill: <= 2 ordered."""
import json
import os
import sys

import numpy as np

run = sys.argv[1]
FAM = {"qwen": ["qwen0.5b", "qwen1.5b", "qwen3b"], "smollm": ["smollm360m", "smollm1.7b"], "pythia": ["pythia410m", "pythia1.4b"]}
disc = {}
for fam, ms in FAM.items():
    for m in ms:
        p = os.path.join(run, f"{m}.json")
        if not os.path.exists(p):
            continue
        rows = [r for r in json.load(open(p))["rows"] if r.get("used")]
        if len(rows) < 8:
            print(f"{m:11s} n {len(rows)} not eligible"); continue
        dist = lambda f: (float(np.median([r[f"E|XY_{f}"] for r in rows])) + 1 - float(np.median([r[f"E|YX_{f}"] for r in rows]))) / 2
        dd = {f: dist(f) for f in ("plain", "rumour", "claimed", "hear")}
        disc[m] = (dd["rumour"] + dd["claimed"]) / 2 - dd["plain"]
        print(f"{m:11s} n {len(rows):2d} dist " + " ".join(f"{f} {v:.2f}" for f, v in dd.items()) + f" | discount (new wordings) {disc[m]:+.2f}")
pairs = [(a, b) for ms in FAM.values() for i, a in enumerate(ms) for b in ms[i + 1:] if a in disc and b in disc]
ordered = sum(disc[b] > disc[a] for a, b in pairs)
gap = disc.get("qwen3b", np.nan) - disc.get("qwen0.5b", np.nan)
print(f"ordered {ordered}/{len(pairs)}; qwen3b - qwen0.5b {gap:+.2f} -> H-055 "
      f"{'CONFIRMED' if ordered >= 4 and gap >= 0.15 else 'not confirmed'}; kill {'met' if ordered <= 2 else 'not met'}")
