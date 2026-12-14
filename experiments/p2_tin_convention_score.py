"""Score G5 / H-056 (FINDINGS 2026-12-14 expectations)."""
import json
import sys

import numpy as np

r = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "runs/p2-tin-convention/results.json"))
LM = ["qwen0.5b", "qwen1.5b", "qwen3b", "smollm1.7b", "olmo1b"]
IMG = ["dinov2s", "vit-sup"]
for v in ["dinov2s", "vit-sup", "clip-vis", "vit-rand"]:
    for g in ("natural", "functional", "convention"):
        key = "partial" if v != "vit-rand" else "rsa"
        vals = [r[f"{g}|{v}|{m}"][key] for m in LM]
        rnd = r[f"{g}|{v}|rand:qwen1.5b"]["rsa"]
        extra = f" p(conv) {np.median([r[f'{g}|{v}|{m}']['p'] for m in LM]):.3f}" if g == "convention" else ""
        print(f"{v:9s} {g:10s} {key} mean {np.mean(vals):+.2f} ({min(vals):+.2f}..{max(vals):+.2f}) | rand LM rsa {rnd:+.2f}{extra}")
mean = lambda g, vs, k="partial": float(np.mean([r[f"{g}|{v}|{m}"][k] for v in vs for m in LM]))
c1 = mean("natural", IMG) - mean("convention", IMG)
c2 = (mean("convention", ["clip-vis"]) - mean("convention", IMG)) - (mean("natural", ["clip-vis"]) - mean("natural", IMG))
c3 = max(abs(r[f"{g}|{v}|rand:qwen1.5b"]["rsa"]) for g in ("natural", "functional", "convention") for v in ["dinov2s", "vit-sup", "clip-vis"])
print(f"C1 natural - convention (image-only partial) {c1:+.2f} -> {'met' if c1 >= 0.10 else 'not met'}; kill {'met' if c1 <= 0 else 'not met'}")
print(f"C2 CLIP advantage, convention minus natural {c2:+.2f} -> {'met' if c2 >= 0.05 else 'not met'}")
print(f"C3 max |random-LM sub-RSA| {c3:.2f} -> {'clean' if c3 < 0.1 else 'surface confound present'}")
print(f"functional (image-only partial) {mean('functional', IMG):+.2f}")
