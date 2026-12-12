"""Score runs/p2_structure/results.json against the 2026-12-12 15:00 pre-registration (FINDINGS).
python3 -m experiments.p2_structure_score  -> runs/p2_structure/score.json"""
import json, os
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
R = json.load(open(os.path.join(ROOT, "runs/p2_structure/results.json")))
M1 = ["qwen1.5b", "smollm1.7b", "olmo1b", "qwen3b"]
GE1B = ["qwen1.5b", "qwen3b", "smollm1.7b", "olmo1b", "pythia1.4b"]
TRAINED = ["qwen0.5b", "qwen1.5b", "qwen3b", "smollm360m", "smollm1.7b", "olmo1b", "pythia410m", "pythia1.4b"]
RANDOM = ["rand:qwen1.5b", "rand:pythia410m"]
out = {}
# 1. geometry vs function
fun = {k: v["functional"] for k, v in R["pairs"].items() if v.get("functional")}
p1 = {}
for met in ("cka", "rsa", "mknn"):
    s = [f[f"spearman_{met}_vs_transfer"] for f in fun.values()]
    diff = sum(f[f"{met}_argmax_cell"] != f["transfer_argmax_cell"] for f in fun.values())
    p1[met] = dict(median=float(np.median(s)), min=float(min(s)), max=float(max(s)), n_above_08=int(sum(x > 0.8 for x in s)), argmax_differs=int(diff), n=len(s))
p1["pred_met"] = all(0.2 <= p1[m]["median"] <= 0.7 and p1[m]["n_above_08"] == 0 for m in ("cka", "rsa", "mknn")) and p1["cka"]["argmax_differs"] >= 8
p1["killed"] = all(p1[m]["median"] <= 0 for m in ("cka", "rsa", "mknn"))
out["P1_geometry_vs_function"] = p1
# 2. offsets (geometric best partner, CKA) for the 12 M1 pairs
offs = {k: R["pairs"][k]["cka_mean_abs_depth_offset"] for k in fun}
p2 = dict(per_pair=offs, n_le_015=int(sum(v <= 0.15 for v in offs.values())), mean=float(np.mean(list(offs.values()))))
p2["pred_met"] = p2["n_le_015"] >= 8
out["P2_offset"] = p2
# 3. language band
p3 = {}
for m in TRAINED + RANDOM:
    c = R["language"][m]["curve"]; L = len(c["de"]) - 1
    row = {}
    for lg in ("de", "fr", "uk", "ru"):
        a = np.array(c[lg]); i = int(a.argmax()); row[lg] = dict(peak=float(a.max()), layer=i, rel=i / L, peak_beyond0=float(a[1:].max()))
    p3[m] = row
ok3 = all(0.2 <= p3[m][lg]["rel"] <= 0.8 and p3[m][lg]["peak"] >= 0.40 for m in GE1B for lg in ("de", "fr"))
ok3b = all(max(p3[m]["uk"]["peak"], p3[m]["ru"]["peak"]) < min(p3[m]["de"]["peak"], p3[m]["fr"]["peak"]) for m in GE1B)
ok3c = all(p3[m][lg]["peak_beyond0"] <= 0.05 for m in RANDOM for lg in ("de", "fr", "uk", "ru"))
pk = {m: np.mean([p3[m][lg]["peak"] for lg in ("de", "fr", "uk", "ru")]) for m in GE1B}
ok3d = min(pk, key=pk.get) == "pythia1.4b"
out["P3_language"] = dict(per_model=p3, band_and_peak=ok3, uk_ru_lower=ok3b, random_floor=ok3c, pythia_lowest_ge1b=ok3d)
# 4. senses
p4 = {}
for m in TRAINED + RANDOM:
    a = np.array(R["senses"][m]["margin"]); p4[m] = dict(peak=float(a.max()), layer=int(a.argmax()), max_abs_beyond0=float(np.abs(a[1:]).max()))
out["P4_senses"] = dict(per_model=p4, trained_ge1b=all(p4[m]["peak"] > 0.05 for m in GE1B),
                       random_within_002=all(p4[m]["max_abs_beyond0"] <= 0.02 for m in RANDOM))
out["basis"] = R["basis"]
json.dump(out, open(os.path.join(ROOT, "runs/p2_structure/score.json"), "w"), indent=1)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("per_model", "per_pair")} for k, v in out.items()}, indent=1))
