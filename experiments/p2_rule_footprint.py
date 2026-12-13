"""Exploratory (FINDINGS 2026-12-13): size of each operator rule's late footprint on the query tokens,
rel = ||B_clean - B_flip|| / ||B_flip|| (Frobenius over query positions, layer round(0.75 L)), val twins,
compared with whole-state-map transfer from earlier runs (post-hoc 'footprint' hypothesis after H-039).

    python3 -m experiments.p2_rule_footprint
"""
import json, os
import numpy as np
from experiments.p2_stitch import all_states, build_pairs, layer_for
from lab import models
from lab.runs import Logger, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
cfg = dict(name="p2-rule-footprint", date="2026-12-13", mode="exploratory", seed=0, splits=["val"], contrast_items=True,
           rules=["operator/plusk", "operator/plus2", "operator/times1", "operator/opswap", "operator/ordswap"],
           max_pairs_per_rule=20, fracs=[0.5, 0.75], models=["qwen0.5b", "qwen1.5b", "qwen3b"])
run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
log = Logger(os.path.join(run, "log.txt"))
res = {}
for m in cfg["models"]:
    model, tok = models.load(m); L = models.n_layers(model)
    pairs = build_pairs(cfg, tok)
    layers = sorted({layer_for(L, f) for f in cfg["fracs"]})
    C = all_states(model, tok, [p["ic"] for p in pairs], layers)
    F = all_states(model, tok, [p["if_"] for p in pairs], layers)
    for f in cfg["fracs"]:
        l = layer_for(L, f)
        for k in cfg["rules"]:
            vals, cos = [], []
            for i, p in enumerate(pairs):
                if p["key"] != k:
                    continue
                Q = list(range(len(p["ic"]) - len(p["after"]) + len(p["rest"]), len(p["ic"])))
                c, fl = C[i][l][Q].astype(np.float64), F[i][l][Q].astype(np.float64)
                vals.append(np.linalg.norm(c - fl) / np.linalg.norm(fl))
            res[f"{m}|{f}|{k}"] = dict(rel=float(np.median(vals)), n=len(vals))
            log(f"[fp] {m} f={f} {k} rel={np.median(vals):.3f} n={len(vals)}")
    del model
json.dump(res, open(os.path.join(run, "footprint.json"), "w"), indent=1)
