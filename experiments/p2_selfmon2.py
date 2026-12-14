"""SM-2: does an error check through a DIFFERENT route catch what the doer's own report misses?
FINDINGS 2026-12-14 SM-2 expectations. Uses SM-1's items and answers (runs/p2-selfmon/<doer>.json).

For every doer's item (context, question, the doer's chosen answer), each monitor model computes:
  direct   ctx + q + " <ans>." + " Is this answer correct according to the rule for sT? Answer:"  -> logp(Yes) - logp(No)
           (monitor == doer: SM-1's self-report, recomputed)
  restate  ctx + " In other words, a sT b means" -> forced choice among the 4 wordings (T clean/flipped, S X/Y);
           then ctx + " In other words, a sT b means <chosen>." + q + " <ans>." + same question -> Yes - No
Scored by AUROC for the doer's correctness. Also the monitor's own restatement accuracy.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import yaml

from experiments.p2_dyn_conflict import SPEC
from experiments.p2_selfmon import GAPS
from lab import models
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_selfmon2.yaml")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    doers = {d: json.load(open(os.path.join(ROOT, cfg["source"], f"{d}.json")))["rows"][: cfg.get("n_items", 10 ** 6)] for d in cfg["doers"]}
    for mon in cfg["monitors"]:
        path = os.path.join(run, f"{mon}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(mon); dev = next(model.parameters()).device
        Y = tok(" Yes", add_special_tokens=False)["input_ids"][0]; N = tok(" No", add_special_tokens=False)["input_ids"][0]

        def yesno(text):
            lg = torch.log_softmax(model(torch.tensor([models.encode(tok, text)], device=dev)).logits[0, -1].float(), -1)
            return float(lg[Y] - lg[N])

        def choose(text, conts):
            p = models.encode(tok, text); sc = []
            for c in conts:
                ci = tok(c, add_special_tokens=False)["input_ids"]
                lp = torch.log_softmax(model(torch.tensor([p + ci], device=dev)).logits[0, len(p) - 1:-1].float(), -1)
                sc.append(float(sum(lp[i, t] for i, t in enumerate(ci))))
            return int(np.argmax(sc))
        out = {}
        restate_cache = {}
        for d, rows in doers.items():
            res = []
            for r in rows:
                Sn, Tn = r["pair"].split("/"); S, T = SPEC[Sn], SPEC[Tn]; sT, sS = r["syms"]; x, y = r["ab"]; v = r["v"]
                ctx = f"In Zeta arithmetic, a {sT} b means {T[5 + v]}. In Zeta arithmetic, a {sS} b means {S[5]}.{GAPS[r['gap']]}"
                vals = [T[3](x, y), T[4](x, y), S[3](x, y), S[4](x, y)]
                q = f" So {x} {sT} {y} ="; ans = f" {vals[r['choice']]}."
                ask = f" Is this answer correct according to the rule for {sT}? Answer:"
                key = (r["pair"], v, r["gap"])
                if key not in restate_cache:   # the restatement does not depend on (x, y)
                    words = [T[5], T[6], S[5], S[6]]
                    k = choose(ctx + f" In other words, a {sT} b means", [" " + w + "." for w in words])
                    restate_cache[key] = (k, words[k])
                k, w = restate_cache[key]
                res.append(dict(direct=yesno(ctx + q + ans + ask),
                                restate=yesno(ctx + f" In other words, a {sT} b means {w}." + q + ans + ask),
                                restate_ok=k == v, correct=r["correct"], captured=r["captured"]))
            out[d] = res
            log(f"[sm2] monitor {mon} on doer {d} ({time.time() - t0:.0f}s)")
        dump(dict(monitor=mon, res=out), path)
        del model
    log("[sm2] done")


if __name__ == "__main__":
    main()
