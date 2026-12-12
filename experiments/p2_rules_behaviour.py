"""Phase 2, step 3 prerequisite (exploratory): do models apply each invented rule in context?

For every rule item (val split by default): log P(answer) vs log P(alt) after rule + query (teacher-forced,
lab.score), for the clean rule and its flipped twin, and for the query alone (prior). A rule counts as
learned when accuracy is high for BOTH clean and flipped (so it is not the prior). Output:
runs/p2_rules_behaviour/<model>.json.   python3 -m experiments.p2_rules_behaviour --models qwen1.5b --split val
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

from lab import models
from lab.data.rules import all_items
from lab.runs import Logger, dump
from lab.score import candidate_logprobs

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen1.5b")
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    out_dir = os.path.join(ROOT, "runs", "p2_rules_behaviour_v2")
    os.makedirs(out_dir, exist_ok=True)
    log = Logger(os.path.join(out_dir, "log.txt"))
    items = [i for i in all_items() if i["split"] == a.split]
    for m in a.models.split(","):
        path = os.path.join(out_dir, f"{m.replace(':', '_')}_{a.split}.json")
        if os.path.exists(path):
            continue
        model, tok = models.load(m)
        P, C = [], []
        for it in items:
            for prompt in (it["rule_text"] + it["query"], it["query"].lstrip()):
                P += [prompt, prompt]
                C += [it["answer"], it["alt"]]
        lp = candidate_logprobs(model, tok, P, C, batch_size=32).reshape(len(items), 2, 2)
        res = defaultdict(lambda: defaultdict(list))
        per_item = []
        groups = defaultdict(list)  # (rule, labels, flipped) -> indices, for threshold-free / calibrated scores
        for i, (it, l) in enumerate(zip(items, lp)):
            key = f"{it['family']}/{it['rule']}"
            fl = "flipped" if it["flipped"] else "clean"
            res[key][fl].append(float(l[0, 0] > l[0, 1]))
            res[key]["margin_" + fl].append(float(l[0, 0] - l[0, 1]))
            if not it["flipped"]:
                res[key]["prior_agrees_clean"].append(float(l[1, 0] > l[1, 1]))
            # fixed axis: log p(label shown for positives) - log p(other label), with and without rule
            sgn = 1.0 if it["positive"] else -1.0
            per_item.append(dict(key=key, flipped=it["flipped"], labels=it["labels"], entity=it["entity"],
                                 positive=it["positive"], m_rule=sgn * float(l[0, 0] - l[0, 1]),
                                 m_prior=sgn * float(l[1, 0] - l[1, 1])))
            groups[(key, it["labels"], it["flipped"])].append(i)
        # Calibrated scores (added 2026-12-12 15:20 after seeing raw val accuracy at exactly 0.50: a label
        # bias makes raw accuracy blind to rule use; exploratory definition). Within each group the two
        # classes are separated on the fixed axis -> AUROC; calibrated acc = threshold at the group mean.
        for (key, li, fl), idx in groups.items():
            mr = np.array([per_item[i]["m_rule"] for i in idx]); y = np.array([per_item[i]["positive"] for i in idx])
            mp = np.array([per_item[i]["m_prior"] for i in idx])
            if y.all() or not y.any():  # operator: single class -> use rule-minus-prior shift
                res[key]["cal_" + ("flipped" if fl else "clean")].append(float(np.mean(mr - mp > 0)))
                continue
            pos, neg = mr[y], mr[~y]
            auc = float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))
            res[key]["auroc_" + ("flipped" if fl else "clean")].append(auc)
            res[key]["cal_" + ("flipped" if fl else "clean")].append(float(np.mean((mr > mr.mean()) == y)))
        summ = {k: {c: float(np.mean(v)) for c, v in d.items()} | {"n": len(d["clean"])} for k, d in res.items()}
        dump(dict(model=m, split=a.split, rules=summ, items=per_item), path)
        for k, s in summ.items():
            log(f"[rules] {m} {k}: clean {s['clean']:.2f} flipped {s['flipped']:.2f} prior {s['prior_agrees_clean']:.2f} "
                f"| cal {s.get('cal_clean', float('nan')):.2f}/{s.get('cal_flipped', float('nan')):.2f} "
                f"auroc {s.get('auroc_clean', float('nan')):.2f}/{s.get('auroc_flipped', float('nan')):.2f} (n={s['n']})")
        del model
