"""Score COM-2 (FINDINGS 2026-12-14 'Expectations: COM-2'). Usage: python3 -m experiments.p2_com2_score [RUN]"""
import json
import os
import sys

import numpy as np
import yaml

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-com2"
cfg = yaml.safe_load(open(os.path.join(run, "config.yaml")))
ATT = ("colour", "material"); GOLD = {"colour": "c", "material": "m"}; WG = {"colour": "wc", "material": "wm"}
out = {}
for m in cfg["receivers"]:
    p = os.path.join(run, f"{m}.json")
    if not os.path.exists(p):
        continue
    rows = json.load(open(p))["rows"]
    acc = lambda key, att: float(np.mean([r[f"{key}|{att}"] == r[GOLD[att]] for r in rows]))
    ceil = {a: acc("text2", a) for a in ATT}
    info = lambda key: float(np.mean([(acc(key, a) - 1 / 8) / (ceil[a] - 1 / 8) for a in ATT]))
    wrongf = lambda key: float(np.mean([np.mean([r[f"{key}|{a}"] == r[WG[a]] for r in rows]) for a in ATT]))
    res = dict(text2=ceil, text={k: info(k) for k in ("none", "text1", "struct")}, lat={}, wrong_follow={})
    senders = ["self", "wrong", "noise"] + [f"cross_{s}" for s in cfg["models"] if s != m]
    for s in senders:
        for f in cfg["fracs"]:
            for pos in ("ctxend", "last"):
                for mode in cfg["modes"]:
                    k = f"{s}@{f}|{pos}|{mode}"
                    res["lat"][k] = info(k)
                    if s == "wrong":
                        res["wrong_follow"][k] = wrongf(k)
    best = lambda s, pos=None: max((v, k) for k, v in res["lat"].items() if k.startswith(s + "@") and (pos is None or f"|{pos}|" in k))
    res["best_self_ctxend"], res["best_self_last"] = best("self", "ctxend"), best("self", "last")
    res["best_mean_last"] = max(v for k, v in res["lat"].items() if k.startswith("self@") and "|last|mean" in k)
    res["best_replace_last"] = max(v for k, v in res["lat"].items() if k.startswith("self@") and "|last|replace" in k)
    res["max_noise"] = max(v for k, v in res["lat"].items() if k.startswith("noise@"))
    res["best_cross"] = {s: best(f"cross_{s}") for s in cfg["models"] if s != m}
    out[m] = res
    print(f"\n== {m}  text2 acc {ceil}  text info {res['text']}")
    for pos in ("ctxend", "last"):
        for mode in cfg["modes"]:
            line = "  ".join(f"{s[:12]:>12s} " + "/".join(f"{res['lat'][f'{s}@{f}|{pos}|{mode}']:+.2f}" for f in cfg["fracs"]) for s in senders)
            print(f"  {pos:6s} {mode:7s} {line}")
    print("  wrong follows wrong attrs:", {k: round(v, 2) for k, v in res["wrong_follow"].items() if v > 0.2})
R = list(out.values())
E = dict(E1=sum(r["best_self_ctxend"][0] >= 0.5 for r in R), E2=sum(r["best_mean_last"] > r["best_replace_last"] for r in R),
         E3=sum(r["best_self_last"][0] >= 0.25 for r in R), E5_max_noise=max(r["max_noise"] for r in R), n=len(R))
print("\nexpectations:", E)
json.dump(dict(per_receiver=out, E=E), open(os.path.join(run, "score.json"), "w"), indent=1, default=str)
