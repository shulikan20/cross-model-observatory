"""M5 scorer (FINDINGS 2026-12-14 M5 expectations). Per target LM: image-only vision -> LM leave-two-relations-out
2v2 'cross' (as H-033 B2), mean over dinov2s/vit-sup cls/mean; plus the LM's own S2 layout4 decodability."""
import json, sys
import numpy as np

split = sys.argv[1] if len(sys.argv) > 1 else "explore"
d = json.load(open(f"runs/p2-relations/results_v2_{split}_m5.json"))
F2, S2 = d["F2"], d["S2"]
img = ["dinov2s|cls", "dinov2s|mean", "vit-sup|cls", "vit-sup|mean"]
T = ["qwen1.5b", "qwen3b", "smollm1.7b", "olmo1b", "pythia160m", "enc:bert", "enc:roberta", "enc:rand-bert", "rand:qwen1.5b"]
out = {}
for m in T:
    c = float(np.mean([F2[f"{v}~{m}|v2l"]["cross"] for v in img]))
    pf = float(max(F2[f"pixels~{m}|v2l"]["cross"], F2[f"pixels-rgb~{m}|v2l"]["cross"]))
    vr = float(np.mean([F2[f"vit-rand|{t}~{m}|v2l"]["cross"] for t in ("cls", "mean")]))
    clip = float(np.mean([F2[f"clip-vis|{t}~{m}|v2l"]["cross"] for t in ("cls", "mean")]))
    out[m] = dict(cross=c, pixel_floor=pf, vitrand=vr, clip=clip, text_layout4=S2[m]["layout4"])
    print(f"{m:15s} image-only {c:.3f} | pixels {pf:.3f} | vit-rand {vr:.3f} | clip {clip:.3f} | LM layout4 {S2[m]['layout4']:.2f}")
ar_big = np.mean([out[m]["cross"] for m in T[:4]])
mlm = np.mean([out[m]["cross"] for m in ("enc:bert", "enc:roberta")])
small = out["pythia160m"]["cross"]
floor = max(out["enc:rand-bert"]["cross"], out["rand:qwen1.5b"]["cross"])
print(f"AR 1-3B {ar_big:.3f} | AR 160M {small:.3f} | MLM {mlm:.3f} | random-LM floor {floor:.3f}")
v = dict(E1_same=bool(mlm >= 0.75 and abs(mlm - ar_big) <= 0.10),
         E2_mlm_lower=bool(mlm <= min(ar_big, small) - 0.10),
         E3_above_floor=bool(mlm >= floor + 0.10))
print(v)
json.dump(dict(per=out, ar_big=ar_big, ar_small=small, mlm=mlm, floor=floor, **v),
          open(f"runs/p2-relations/score_m5_{split}.json", "w"), indent=1)
