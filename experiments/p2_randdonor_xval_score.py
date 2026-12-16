"""D-048 cross-validated random-donor audit (FINDINGS 2026-12-16, written before the test runs).

The D-047 scorers took the best of 4 layer pairs on the same split they scored. With small or noisy effects that
maximum favours whichever donor is noisier. Here the layer pair is chosen per (rule, donor, recipient) on the VAL
randdonor run and read once on the TEST run, as the original H-024 / H-031 confirmations did.

  mode h024: classify1 rules, token group diffw, statistic a1 - max(randrot, noise, shuffit)   (p2_rule_transplant_randdonor_score)
  mode h031: operator rules, token group restw, statistic (rep_c - rep_f) - (repsh_c - repsh_f)  (p2_rule_transplant_rep_randdonor_score)
Median over cells by donor kind; ratio = random / trained.
Reading (D-047): generic if >= 0.5; donor-specific if <= 0.2; otherwise intermediate. If the trained median is <= 0,
the reading is 'no trained effect' and the ratio is not interpreted.

    python3 experiments/p2_randdonor_xval_score.py h024 runs/p2-rule-transplant-randdonor runs/p2-rule-transplant-randdonor-test
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np


def cells(run, mode, group="restw"):
    """(rule, A, B) -> {layer: statistic}."""
    out = defaultdict(dict)
    for p in glob.glob(os.path.join(run, "*.json")):
        R = json.load(open(p))
        if "summary" not in R:
            continue
        B = R["recipient"]; c = defaultdict(dict)
        for k, v in R["summary"].items():
            parts = k.split("|")
            if len(parts) != 5:
                continue
            rule, A, lay, g, stat = parts
            if mode == "h024" and rule.startswith("classify1/") and g == "diffw":
                c[(rule, A, lay)][stat] = v["mean"]
            elif mode in ("h031", "rep") and rule.startswith("operator/") and g == (group if mode == "rep" else "restw"):
                c[(rule, A, lay)][stat] = v["mean"]
        for (rule, A, lay), x in c.items():
            if A == B:
                continue
            if mode == "h024" and "a1" in x:
                out[(rule, A, B)][lay] = x["a1"] - max(x.get(y, 0) for y in ("randrot", "noise", "shuffit"))
            elif mode in ("h031", "rep") and "rep_c" in x:
                out[(rule, A, B)][lay] = (x["rep_c"] - x["rep_f"]) - (x["repsh_c"] - x["repsh_f"])
    return out


def xval(mode, val_run, test_run, group="restw"):
    """Choose the layer on val per cell, read test; -> dict of medians (no file written)."""
    V, T = cells(val_run, mode, group), cells(test_run, mode, group)
    read = {}
    for key, lv in V.items():
        if key not in T:
            continue
        lay = max(lv, key=lv.get)
        if lay in T[key]:
            read[key] = dict(layer=lay, val=lv[lay], test=T[key][lay], test_layer_mean=float(np.mean(list(T[key].values()))))
    out = {"mode": mode, "val_run": val_run, "test_run": test_run}
    for kind in ("trained", "random"):
        v = [r for k, r in read.items() if k[1].startswith("rand") == (kind == "random")]
        out[f"{kind} n"] = len(v)
        out[f"{kind} median test (val-chosen layer)"] = float(np.median([r["test"] for r in v])) if v else float("nan")
        out[f"{kind} median val (same layer, selected)"] = float(np.median([r["val"] for r in v])) if v else float("nan")
        out[f"{kind} median test layer-mean (secondary)"] = float(np.median([r["test_layer_mean"] for r in v])) if v else float("nan")
    out["per random donor (median test)"] = {A: float(np.median([r["test"] for k, r in read.items() if k[1] == A]))
                                             for A in sorted({k[1] for k in read if k[1].startswith("rand")})}
    t, r = out["trained median test (val-chosen layer)"], out["random median test (val-chosen layer)"]
    if not t > 0:
        out["ratio"], out["reading"] = float("nan"), "no trained effect"
    else:
        out["ratio"] = r / t
        out["reading"] = "generic" if r >= 0.5 * t else ("donor-specific" if r <= 0.2 * t else "intermediate")
    return out


def main(mode, val_run, test_run):
    out = xval(mode, val_run, test_run)
    s = json.dumps(out, indent=1)
    print(s); open(os.path.join(test_run, "score.txt"), "w").write(s + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
