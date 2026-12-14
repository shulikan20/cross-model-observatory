"""A-nec2 follow-up (exploratory): per-position share of the plain-language clean-flipped difference along the code
direction, and per-position difference norms, at f 0.75. No interventions. FINDINGS 2026-12-14."""
import os
import sys
from collections import Counter

import numpy as np
import torch
import yaml

from experiments.p2_code_generalise import qpos, targets
from experiments.p2_stitch import all_states, build_pairs, layer_for
from lab import models
from lab.runs import dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
torch.set_grad_enabled(False)
cfg = yaml.safe_load(open("configs/p2_code_necessity_matched.yaml")); cfg["name"] = "p2-code-share-positions"
run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
rules = cfg["rules"]
tcfg = dict(cfg, splits=["train"], rules=[f"operator/{r}" for r in rules], max_pairs_per_rule=cfg["max_train_pairs_per_rule"])
ab = [(x, y) for x in range(1, 10) for y in range(1, 10) if x != y]
rng = np.random.default_rng(cfg["seed"]); ab = [ab[i] for i in rng.permutation(len(ab))[: cfg["n_ab"]]]
out = {}
for m in sys.argv[1:]:
    model, tok = models.load(m); l = layer_for(models.n_layers(model), 0.75)
    tp = build_pairs(tcfg, tok)
    TC = all_states(model, tok, [p["ic"] for p in tp], [l]); TF = all_states(model, tok, [p["if_"] for p in tp], [l])
    for r in rules:
        idx = [i for i, p in enumerate(tp) if p["key"] == f"operator/{r}"]
        n = Counter(len(qpos(tp[i])) for i in idx).most_common(1)[0][0]
        code = np.mean([(TC[i][l] - TF[i][l])[qpos(tp[i])] for i in idx if len(qpos(tp[i])) == n], 0)
        sh, nm = {}, {}
        for it in targets(tok, r, "nl", ab):
            k = min(len(code), it["nseg"])
            c = all_states(model, tok, [it["ic"]], [l])[0][l][-k:].astype(np.float64)
            f = all_states(model, tok, [it["if_"]], [l])[0][l][-k:].astype(np.float64)
            d = c - f; u = code[-k:] / np.linalg.norm(code[-k:], axis=-1, keepdims=True)
            s = (d * u).sum(-1) ** 2 / ((d ** 2).sum(-1) + 1e-12)
            for j in range(k):  # j = position counted from the end (1 = last)
                sh.setdefault(k - j, []).append(float(s[j])); nm.setdefault(k - j, []).append(float(np.linalg.norm(d[j])))
        out[f"{m}|{r}"] = {pos: dict(share=float(np.median(sh[pos])), norm=float(np.median(nm[pos])), n=len(sh[pos])) for pos in sorted(sh)}
        print(m, r, " ".join(f"[-{pos}] share {v['share']:.2f} |d| {v['norm']:.0f}" for pos, v in sorted(out[f'{m}|{r}'].items())))
    del model
dump(out, os.path.join(run, "shares.json"))
