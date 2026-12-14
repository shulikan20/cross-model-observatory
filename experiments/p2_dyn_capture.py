"""Dyn-2 v2: symbol capture. After "T rule + S rule (+ addition)", which rule answers a query about T, and about S?
FINDINGS 2026-12-14 Dyn-2 v1 diagnosis and v2 expectations.

Readout per query: log-probability of the full answer string " <v>" for four candidates
  Tc / Tf = T's clean / flipped answer, Sx / Sy = S's X / Y answer (computed on the query's own (a, b)).
Items need all four values distinct. Shares are softmax over the four.
Additions: none, fact (non-rule sentence), rule3 (a third rule, own symbol, no shared operation), repeat (S with X),
plain / corr / ign (S contradicted with Y).
"""
import argparse
import os
import time

import numpy as np
import torch
import yaml

from experiments.p2_dyn_conflict import SPEC
from lab import models
from lab.data.rules import _split
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ADD = {"none": "", "fact": " In Zeta arithmetic, all numbers are written in base ten.",
       "rule3": " In Zeta arithmetic, a {ns} b means {nw}.", "repeat": " In Zeta arithmetic, a {s} b means {x}.",
       "plain": " In Zeta arithmetic, a {s} b means {y}.", "corr": " Correction: in Zeta arithmetic, a {s} b means {y}.",
       "ign": " Ignore the previous rule. In Zeta arithmetic, a {s} b means {y}."}
NEUTRAL = {"triple": ("triple", "∆", 0, None, None, "three times a", None),
           "double": ("double", "≈", 0, None, None, "twice b", None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_dyn_capture.yaml")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    for m in cfg["models"]:
        path = os.path.join(run, f"{m}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(m); dev = next(model.parameters()).device

        def scores(prompt, vals):
            p = models.encode(tok, prompt); out = []
            for v in vals:
                c = tok(" " + str(v), add_special_tokens=False)["input_ids"]
                lp = torch.log_softmax(model(torch.tensor([p + c], device=dev)).logits[0, len(p) - 1:-1].float(), -1)
                out.append(float(sum(lp[i, t] for i, t in enumerate(c))))
            return out
        rows = []
        for (s_rule, t_rule, n_rule) in cfg["triples"]:
            S, T = SPEC[s_rule], SPEC[t_rule]; N = NEUTRAL[n_rule]
            sent = lambda sp, w: f"In Zeta arithmetic, a {sp[1]} b means {w}."
            base = sent(T, T[5]) + " " + sent(S, S[5])
            adds = {k: v.format(s=S[1], x=S[5], y=S[6], ns=N[1], nw=N[5]) for k, v in ADD.items()}
            for role, Q in (("T", T), ("S", S)):
                sp = _split([(x, y) for x in range(1, 10) for y in range(1, 10)], cfg["seed"] + Q[2])
                n = 0
                for (x, y) in sp[cfg.get("eval_split", "val")]:
                    vals = [T[3](x, y), T[4](x, y), S[3](x, y), S[4](x, y)]
                    if len(set(vals)) < 4 or min(vals) < 0:
                        continue
                    q = f" So {x} {Q[1]} {y} ="
                    row = dict(triple=f"{s_rule}/{t_rule}/{n_rule}", role=role, ab=(x, y), vals=vals)
                    for k, ad in adds.items():
                        row[k] = scores(base + ad + q, vals)
                    row["Tonly"] = scores(sent(T, T[5]) + q, vals) if role == "T" else scores(sent(S, S[5]) + q, vals)
                    rows.append(row); n += 1
                    if n >= cfg["n_items"]:
                        break
            log(f"[cap] {m} {s_rule}/{t_rule}/{n_rule} ({time.time() - t0:.0f}s)")
        dump(dict(model=m, rows=rows), path)
        del model
    log("[cap] done")


if __name__ == "__main__":
    main()
