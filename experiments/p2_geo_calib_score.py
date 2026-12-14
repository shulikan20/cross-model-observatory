"""Score GC-1 against the pre-registered survival rules and expectations (FINDINGS 2026-12-14 'Expectations: GC-1')."""
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN = os.path.join(ROOT, "runs", "p2-geo-calib")
TR = ["qwen0.5b", "qwen1.5b", "qwen3b", "smollm1.7b", "olmo1b"]
IO = [f"{v}|{m}" for v in ("dinov2s", "vit-sup") for m in TR]


def load(name):
    p = os.path.join(RUN, name)
    return json.load(open(p)) if os.path.exists(p) else None


def score_split(g1, fl, tag):
    out = {}
    s = g1["summary"]; c = g1["cells"]
    a, b, cc = s["rsa"]["holm_sig"], s["partial"]["holm_sig"], s["c_rsa_gt_rand"]
    out["H-027"] = dict(a_rsa_holm=a, b_partial_holm=b, c_gt_rand=cc, survives=a >= 8 and b >= 8 and cc == 10,
                        global_cka=s["cka"]["holm_sig"] >= 8, local_mknn5=s["mknn5"]["holm_sig"] >= 8)
    out["E2_cka_frac_lt_mknn_frac"] = int(sum(x < y for x, y in zip(s["ceiling_cka"]["frac"], s["ceiling_mknn5"]["frac"])))
    out["E3_max_le_mid_plus_0.1"] = {k: int(sum(c[i][k + "_max"]["s_cal"] <= c[i][k]["s_cal"] + 0.10 for i in IO))
                                     for k in ("rsa", "cka", "mknn5")}
    out["E4_i2c_holm"] = s["i2c"]["holm_sig"]
    out["E6_rsa_frac_range"] = [min(s["ceiling_rsa"]["frac"]), max(s["ceiling_rsa"]["frac"])]
    out["mknn_k_sweep_mean_cal"] = {k: float(np.mean([c[i][f"mknn{k}"]["s_cal"] for i in IO])) for k in (1, 3, 5, 10)}
    if fl is not None:
        fs = fl["summary"]
        obj, flg = s["rsa"]["mean_cal"], fs["rsa"]["mean_cal"]
        clip = fs["clip_partial_cal"]; img = fs["image_only_partial_cal"]
        out["H-028"] = dict(objects_rsa_cal=obj, flags_rsa_cal=flg, i_ok=flg <= obj / 2,
                            clip_partial_cal=clip, image_only_partial_cal=img, ii_ok=sum(x > img for x in clip) >= 4,
                            flags_holm={k: fs[k]["holm_sig"] for k in ("rsa", "partial", "cka", "mknn5")},
                            flags_mean_cal={k: fs[k]["mean_cal"] for k in ("rsa", "partial", "cka", "mknn5")},
                            flags_mknn_k_sweep={k: float(np.mean([fl["cells"][i][f"mknn{k}"]["s_cal"] for i in IO])) for k in (1, 3, 5, 10)})
        out["H-028"]["survives"] = out["H-028"]["i_ok"] and out["H-028"]["ii_ok"]
    return out


def main():
    res = {}
    for sp in ("explore", "test"):
        g1, fl = load(f"results_g1_{sp}.json"), load(f"results_flags_{sp}.json")
        if g1:
            res[sp] = score_split(g1, fl, sp)
    tin = load("results_tin.json")
    if tin:
        res["tin"] = {k: v for k, v in tin["summary"].items()}
        res["tin"]["refutation_stands"] = tin["summary"]["nat_minus_conv|rsa"] < 0.10
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(RUN, "score.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
