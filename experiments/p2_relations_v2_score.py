"""Score G3b criteria B1-B4 (FINDINGS 2026-12-13 17:12) from results_v2_<split>.json.
Same code for explore and confirm. Usage: python3 -m experiments.p2_relations_v2_score [split]"""
import json, sys
import numpy as np

split = sys.argv[1] if len(sys.argv) > 1 else "explore"
d = json.load(open(f"runs/p2-relations/results_v2_{split}.json"))
S2, F2, S = d["S2"], d["F2"], d["S"]
LM = ["qwen1.5b", "qwen3b", "smollm1.7b", "olmo1b"]
print("split", split)
print("S2 layout4/contact:", {k: (round(v["layout4"], 2), round(v["contact"], 2)) for k, v in S2.items()})
srcs = ["dinov2s|cls", "dinov2s|mean", "vit-sup|cls", "vit-sup|mean", "clip-vis|cls", "clip-vis|mean",
        "vit-rand|cls", "vit-rand|mean", "pixels", "pixels-rgb"]
for dr in ("v2l", "l2v"):
    print(dr, "source: cross[trained LMs] mean | rand-LM cross | antonym mean | contact mean")
    for v in srcs:
        c = [F2[f"{v}~{m}|{dr}"]["cross"] for m in LM]
        a = [F2[f"{v}~{m}|{dr}"]["antonym"] for m in LM]
        ct = [F2[f"{v}~{m}|{dr}"]["contact"] for m in LM]
        print(f"  {v:14s} {np.round(c, 2)} mean {np.mean(c):.3f} | rand {F2[f'{v}~rand:qwen1.5b|{dr}']['cross']:.2f}"
              f" | ant {np.mean(a):.2f} | contact {np.mean(ct):.2f}")
img = ["dinov2s|cls", "dinov2s|mean", "vit-sup|cls", "vit-sup|mean"]
L4 = np.mean([S2[k]["layout4"] for k in img])
pixb = max(S2["pixels"]["layout4"], S2["pixels-rgb"]["layout4"])
vr = np.mean([S2[k]["layout4"] for k in ("vit-rand|cls", "vit-rand|mean")])
out = {"split": split}
out["B1"] = bool(L4 >= pixb + 0.15 and L4 >= vr + 0.1)
print(f"B1 layout4 image-only {L4:.3f} vs pixel floor {pixb:.3f}+0.15, vit-rand {vr:.3f}+0.1 ->", out["B1"])
cr = lambda v, dr="v2l": np.mean([F2[f"{v}~{m}|{dr}"]["cross"] for m in LM])
B2 = np.mean([cr(v) for v in img]); pf = max(cr("pixels"), cr("pixels-rgb"))
vrr = np.mean([cr("vit-rand|cls"), cr("vit-rand|mean")])
rl = np.mean([F2[f"{v}~rand:qwen1.5b|v2l"]["cross"] for v in img])
out["B2"] = bool(B2 >= 0.75 and B2 >= pf + 0.1 and B2 >= vrr + 0.1 and B2 >= rl + 0.1)
print(f"B2 cross v2l image-only {B2:.3f} (>=0.75); pixel floor {pf:.3f}(+0.10); vit-rand {vrr:.3f}(+0.10);"
      f" rand-LM target {rl:.3f}(+0.10) ->", out["B2"])
print(f"   CLIP cross v2l {np.mean([cr('clip-vis|cls'), cr('clip-vis|mean')]):.3f}")
ct = lambda v: np.mean([F2[f"{v}~{m}|v2l"]["contact"] for m in LM])
B3 = np.mean([ct(v) for v in img]); pfc = max(ct("pixels"), ct("pixels-rgb"))
out["B3"] = bool(B3 >= 0.7 and B3 >= pfc + 0.1)
print(f"B3 contact image-only {B3:.3f} (>=0.70), pixel floor {pfc:.3f}(+0.10) ->", out["B3"])
an = [np.mean([F2[f"{v}~{m}|v2l"]["antonym"] for m in LM]) for v in srcs]
out["B4"] = bool(max(an) <= 0.6)
print("B4 antonym max over sources", round(max(an), 3), "(<=0.60) ->", out["B4"])
out.update(L4=L4, B2v=B2, B3v=B3, ant_max=max(an))
json.dump({k: (float(v) if isinstance(v, np.floating) else v) for k, v in out.items()},
          open(f"runs/p2-relations/score_v2_{split}.json", "w"), indent=1)
