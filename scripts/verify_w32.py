"""Audit for the w32 id-reuse bug (FINDINGS 2026-12-13 04:1x). Recompute the baseline margins M_clean / M_flip of the
first N stored items of a run, one model per fresh process (so no stale cache is possible), and compare.
    python3 scripts/verify_w32.py runs/p2-rule-transplant qwen3b [N]
"""
import json, os, sys
from collections import defaultdict
import torch, yaml
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.p2_rule_locus import answer_split, last_logprobs, pair_items, segment
from lab import models
from lab.data.rules import all_items

run, name = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 8
cfg = yaml.safe_load(open(os.path.join(run, "config.yaml")))
stored = json.load(open(os.path.join(run, f"{name}.json")))["items"]
locus = "locus" in run
items = [i for i in all_items(cfg["seed"]) if i["split"] in cfg["splits"] and f"{i['family']}/{i['rule']}" in cfg["rules"]]
pairs = pair_items(items)
cap = cfg.get("max_pairs_per_rule")
if cap:
    k = defaultdict(int); sel = []
    for p in pairs:
        key = f"{p[0]['family']}/{p[0]['rule']}"
        if k[key] < cap:
            sel.append(p); k[key] += 1
    pairs = sel
model, tok = models.load(name); dev = next(model.parameters()).device
j = 0; worst = 0.0
with torch.no_grad():
    for c, f in pairs:
        if j >= N:
            break
        sp = answer_split(tok, c["answer"], f["answer"])
        if locus:
            seg = segment(tok, c, f)
            if seg is None or sp is None:
                continue
            ic, if_ = seg[0] + sp[0], seg[1] + sp[0]
        else:
            if sp is None:
                continue
            ic = models.encode(tok, c["rule_text"] + c["query"]) + sp[0]
            if_ = models.encode(tok, f["rule_text"] + f["query"]) + sp[0]
            if len(ic) != len(if_):
                continue
        s = stored[j]
        if s["entity"] != c["entity"] or s["key"] != f"{c['family']}/{c['rule']}":
            continue  # skipped in the original for a reason not replicated here (e.g. no differing word)
        lp = last_logprobs(model, torch.tensor([ic, if_], device=dev))
        Mc, Mf = float(lp[0, sp[1]] - lp[0, sp[2]]), float(lp[1, sp[1]] - lp[1, sp[2]])
        d = max(abs(Mc - s["M_clean"]), abs(Mf - s["M_flip"])); worst = max(worst, d)
        j += 1
print(f"{run} {name}: checked {j} items, max |diff| = {worst:.3f} -> {'OK' if j and worst < 0.1 else 'MISMATCH'}")
