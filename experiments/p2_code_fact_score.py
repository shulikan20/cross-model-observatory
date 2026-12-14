"""Score RF-1 (FINDINGS 2026-12-14 'Expectations: RF-1'). Usage: python3 -m experiments.p2_code_fact_score RUN_DIR"""
import json
import os
import re
import sys

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-code-fact"
_cfg = __import__("yaml").safe_load(open(os.path.join(run, "config.yaml")))
TG = _cfg["targets"]
SRC = ["own"] + _cfg["sources"] + ["rand"]
PROC = [t for t in TG if t not in ("maxmin", "firstsec")]
out = {}
for fn in sorted(os.listdir(run)):
    if not fn.endswith(".json") or fn.startswith(("config", "results", "score")):
        continue
    d = json.load(open(os.path.join(run, fn))); m = d["model"]; rows = d["rows"]
    res = {"n_used": {}, "own": {}, "ratio": {}, "gate": {}}
    for t in TG:
        R = [r for r in rows if r["target"] == t and r["used"]]
        res["n_used"][t] = len(R)
        own = float(np.median([r["own|0.75|1"] for r in R])) if R else float("nan")
        res["own"][t] = own
        res["gate"][t] = bool(len(R) >= 5 and own >= 0.3)
        res["ratio"][t] = {s: float(np.median([r[f"{s}|0.75|1"] for r in R]) / own) for s in SRC
                           if R and f"{s}|0.75|1" in R[0] and own > 0}
    # operand-order split for firstsec -> maxmin
    R = [r for r in rows if r["target"] == "maxmin" and r["used"] and "firstsec|0.75|1" in r] if "firstsec" in SRC else []
    def ab(r):
        a, b = map(int, re.findall(r"So (\d+) \S+ (\d+) =", r["item"])[0]); return a, b
    gt = [r["firstsec|0.75|1"] for r in R if ab(r)[0] > ab(r)[1]]
    lt = [r["firstsec|0.75|1"] for r in R if ab(r)[0] < ab(r)[1]]
    res["firstsec_to_maxmin_by_order"] = dict(a_gt_b=float(np.median(gt)) if gt else None, n_gt=len(gt),
                                             a_lt_b=float(np.median(lt)) if lt else None, n_lt=len(lt))
    res["geo"] = {k: v for k, v in d["geo"].items() if k.split("|")[2] == "maxmin"}
    out[m] = res
    g = res["gate"]
    print(f"\n{m}: used {res['n_used']} own {{{', '.join(f'{k}: {v:.2f}' for k, v in res['own'].items())}}} gate {g}")
    for t in TG:
        if g[t]:
            print(f"  target {t}: " + " ".join(f"{s} {v:+.2f}" for s, v in res["ratio"][t].items()))
    print("  firstsec->maxmin by order:", res["firstsec_to_maxmin_by_order"])
# accounts per eligible model (procedure codes <-> maxmin)
acc = {}
for m, r in out.items():
    for p in PROC:
        if r["gate"]["maxmin"] and r["gate"][p]:
            x, y = r["ratio"]["maxmin"].get(p), r["ratio"][p].get("maxmin")
            syn = min(r["ratio"]["maxmin"].get("mm_fn", -9), r["ratio"]["maxmin"].get("mm_big", -9))
            lab = ("function" if x >= 0.5 else "wording" if x <= -0.25 else
                   "procedure-specific" if abs(x) < 0.25 and syn >= 0.5 else "unclassified")
            acc[f"{m}|{p}"] = dict(proc_to_maxmin=x, maxmin_to_proc=y, synonyms_min=syn, account=lab)
print("\naccounts:", json.dumps(acc, indent=1))
json.dump(dict(per_model=out, accounts=acc), open(os.path.join(run, "score.json"), "w"), indent=1)
