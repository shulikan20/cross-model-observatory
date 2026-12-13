"""Score G4 / H-035 (FINDINGS 2026-12-13 G4 expectations P0-P4). Usage: python3 -m experiments.p2_relations_stitch_score explore"""
import json, sys
import numpy as np

split = sys.argv[1] if len(sys.argv) > 1 else "explore"
LMS = ["qwen1.5b", "smollm1.7b", "olmo1b", "qwen3b"]
ALPHAS = ["1.0", "3.0"]
R = {m: json.load(open(f"runs/p2-relations-stitch/{split}_{m}.json")) for m in LMS}
for m in LMS:
    d = R[m]
    print(f"{m:11s} layer {d.get('chosen_layer')} (f {d.get('chosen_frac')}) oracle-fit {d['oracle_fit'][str(d['chosen_frac'])]['cross']:.2f} "
          f"oracle-test {d['oracle_test']['cross']:.2f} text {d['text_test']['cross']:.2f}")
    for s in ["dinov2s|mean", "vit-sup|mean", "clip-vis|mean", "vit-rand|mean", "pixels-rgb", "randdir"]:
        print("   ", f"{s:14s}", "  ".join(f"a{a[0]}: cross {d['cells'][f'{s}|{a}']['cross']:.2f} ant {d['cells'][f'{s}|{a}']['antonym']:.2f} "
                                       f"cont {d['cells'][f'{s}|{a}']['contact']:.2f} dmg {d['cells'][f'{s}|{a}']['damage']:+.2f}" for a in ALPHAS))
def best(src, meas="cross"):  # each source gets its best alpha (by mean cross over LMs), same rule for floors
    a = max(ALPHAS, key=lambda a: np.mean([R[m]["cells"][f"{src}|{a}"]["cross"] for m in LMS]))
    return a, float(np.mean([R[m]["cells"][f"{src}|{a}"][meas] for m in LMS]))
out = {"split": split}
out["P0"] = sum(R[m]["oracle_test"]["cross"] >= 0.85 for m in LMS) >= 3
img = ["dinov2s|mean", "vit-sup|mean"]
ic = float(np.mean([best(s)[1] for s in img])); floors = {s: best(s)[1] for s in ["vit-rand|mean", "pixels-rgb", "randdir"]}
out["image_cross"] = ic; out["floors"] = floors; out["clip_cross"] = best("clip-vis|mean")[1]
out["P1"] = bool(ic >= 0.70 and ic >= max(floors.values()) + 0.10)
out["image_contact"] = float(np.mean([best(s, "contact")[1] for s in img])); out["P2"] = out["image_contact"] >= 0.70
out["image_antonym"] = float(np.mean([best(s, "antonym")[1] for s in img])); out["P3"] = out["image_antonym"] <= 0.60
dm = [R[m]["cells"][f"{s}|{best(s)[0]}"]["damage"] for s in img for m in LMS]
out["P4"] = bool(max(dm) <= 1.0); out["damage_max"] = float(max(dm)); out["alpha"] = {s: best(s)[0] for s in img + list(floors) + ["clip-vis|mean"]}
print(json.dumps(out, indent=1))
json.dump(out, open(f"runs/p2-relations-stitch/score_{split}.json", "w"), indent=1)
