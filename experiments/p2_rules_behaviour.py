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
    out_dir = os.path.join(ROOT, "runs", "p2_rules_behaviour")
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
        for it, l in zip(items, lp):
            key = f"{it['family']}/{it['rule']}"
            res[key]["flipped" if it["flipped"] else "clean"].append(float(l[0, 0] > l[0, 1]))
            res[key]["margin_" + ("flipped" if it["flipped"] else "clean")].append(float(l[0, 0] - l[0, 1]))
            if not it["flipped"]:
                res[key]["prior_agrees_clean"].append(float(l[1, 0] > l[1, 1]))
        summ = {k: {c: float(np.mean(v)) for c, v in d.items()} | {"n": len(d["clean"])} for k, d in res.items()}
        dump(dict(model=m, split=a.split, rules=summ), path)
        for k, s in summ.items():
            log(f"[rules] {m} {k}: clean {s['clean']:.2f} flipped {s['flipped']:.2f} prior {s['prior_agrees_clean']:.2f} (n={s['n']})")
        del model
