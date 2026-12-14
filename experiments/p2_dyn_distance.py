"""Dyn-5: is symbol capture an adjacency effect? Distance between the other rule and the question, and order.
FINDINGS 2026-12-14 Dyn-5 expectations (H-061).

Contexts (library symbols), question " So x sT y =" about T:
  TS_k   T rule, S rule, then k neutral sentences (k = 0, 1, 2), question       (S adjacent when k = 0)
  ST_0   S rule, T rule, question                                              (T adjacent: control)
  Tonly  T rule, question                                                      (baseline: does the model follow T?)
Readout: shares of the four full answers (T clean, T flipped, S X, S Y); capture = S share.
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
NEUTRAL = [" In Zeta arithmetic, all numbers are written in base ten.", " Zeta arithmetic is used by the people of Zeta."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_dyn_distance.yaml")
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
        for (Sn, Tn) in cfg["pairs"]:
            S, T = SPEC[Sn], SPEC[Tn]
            sent = lambda sp, w: f"In Zeta arithmetic, a {sp[1]} b means {w}."
            sp = _split([(x, y) for x in range(1, 10) for y in range(1, 10)], cfg["seed"] + T[2])
            n = 0
            for (x, y) in sp[cfg.get("eval_split", "val")]:
                vals = [T[3](x, y), T[4](x, y), S[3](x, y), S[4](x, y)]
                if len(set(vals)) < 4 or min(vals) < 0:
                    continue
                q = f" So {x} {T[1]} {y} ="
                tx, sx = sent(T, T[5]), sent(S, S[5])
                ctx = {"Tonly": tx, "ST_0": sx + " " + tx}
                for k in range(3):
                    ctx[f"TS_{k}"] = tx + " " + sx + "".join(NEUTRAL[:k])
                rows.append(dict(pair=f"{Sn}/{Tn}", ab=(x, y), **{c: scores(t + q, vals) for c, t in ctx.items()}))
                n += 1
                if n >= cfg["n_items"]:
                    break
            log(f"[dist] {m} {Sn}/{Tn} ({time.time() - t0:.0f}s)")
        dump(dict(model=m, rows=rows), path)
        del model
    log("[dist] done")


if __name__ == "__main__":
    main()
