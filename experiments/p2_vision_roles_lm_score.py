"""Score VR-1b / H-066 (FINDINGS 2026-12-14 VR-1b expectations). Usage: python3 experiments/p2_vision_roles_lm_score.py explore"""
import glob, json, os, sys

import numpy as np

split = sys.argv[1] if len(sys.argv) > 1 else "explore"
R = [json.load(open(f)) for f in sorted(glob.glob(f"runs/p2-vision-roles-lm/{split}_*.json"))]
best = lambda acc, src: max(v for k, v in acc.items() if k.split("|")[0] == src)
img, flo, p0, per = [], [], 0, []
for r in R:
    if r.get("stopped"):
        print(f"{r['model']}: stopped ({r['stopped']}); oracle fit {r['oracle_fit']}"); continue
    a = r["acc"]; i = np.mean([best(a, "dinov2s"), best(a, "vit-sup")]); f = max(best(a, s) for s in ("vit-rand", "coords", "randdir"))
    p0 += a["oracle"] >= 0.80; img.append(i); flo.append(f); per.append(i >= f + 0.05)
    print(f"{r['model']:11s} layer {r['layer']} (oracle fit {max(r['oracle_fit'].values()):.2f}, test {a['oracle']:.2f}) | dinov2 {best(a, 'dinov2s'):.2f} "
          f"vit-sup {best(a, 'vit-sup'):.2f} clip {best(a, 'clip-vis'):.2f} | vit-rand {best(a, 'vit-rand'):.2f} coords {best(a, 'coords'):.2f} randdir {best(a, 'randdir'):.2f} | n {r['n']}")
if img:
    I, F = float(np.mean(img)), float(np.mean(flo))
    print(f"\nP0 oracle >= 0.80: {p0}/{len(R)}; image-only mean {I:.3f} vs max-floor mean {F:.3f}; per-LM >= floor + 0.05: {sum(per)}/{len(per)}")
    p1 = I >= 0.65 and I >= F + 0.10 and sum(per) >= 3
    print("H-066:", "P1 met" if p1 else ("killed (no use)" if I <= F + 0.03 else "P1 not met"), "| P0", "ok" if p0 >= 3 else "NOT met (P1 uninterpretable)")
