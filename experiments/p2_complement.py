"""Block C, stage C1: integration of COMPLEMENTARY information through plain channels (exploratory; expectations
FINDINGS 2026-12-13, Block C1). Formation worlds (lab/data/worlds.py). A holds E + R (entity, its relation); B holds
E + U (entity, the rule). Only both together determine the property. Probe " In short, the <ent>" -> margin
m = logp(rule's property) - logp(alternative) (first differing token). Application index
AI = m(matched world) - m(mismatched world), averaged over both twins (flipped) of each world. Conditions (B reads):
  oracle   : E R U                         (one reader with everything, natural order)
  a_alone  : E R                           (A's half only)
  b_alone  : E U                           (B's half only; matched and mismatched contexts identical -> AI = 0)
  text     : E U + SAY + R                 (A's sentence verbatim, appended)
  text1st  : SAY + R + " " + E U           (same, before B's half)
  struct   : E U + " Record: <ent> | <rel> | <obj>."
  sham     : E U + SAY + "The weather is mild today."
  msg_<A>  : E U + SAY + A's own summary ("The <ent>" + A's greedy continuation of E R + " In short, the <ent>")
E_cond = AI_cond / AI_oracle per B (bootstrap over worlds).

    python3 -m experiments.p2_complement --config configs/p2_complement.yaml
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import yaml

from experiments.p2_integration import SAY, margin
from lab import models
from lab.data.worlds import make_worlds
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def contexts(w):
    E, R, U = (w["pieces"][k] for k in "ERU")
    return {"oracle": f"{E} {R} {U}", "a_alone": f"{E} {R}", "b_alone": f"{E} {U}",
            "text": f"{E} {U}{SAY}{R}", "text1st": f"{SAY.lstrip()}{R} {E} {U}",
            "struct": f"{E} {U} Record: {w['ent']} | {w['rel']} | {w['obj']}.",
            "sham": f"{E} {U}{SAY}The weather is mild today."}


@torch.no_grad()
def summary(model, tok, w, dev, max_new=12):
    E, R = w["pieces"]["E"], w["pieces"]["R"]
    ids = models.encode(tok, f"{E} {R}" + w["probe_prop"])
    g = model.generate(torch.tensor([ids], device=dev), max_new_tokens=max_new, do_sample=False,
                       pad_token_id=tok.eos_token_id or 0)
    cont = tok.decode(g[0, len(ids):], skip_special_tokens=True).split(".")[0].split("\n")[0]
    return f"The {w['ent']}{cont}."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_complement.yaml")
    cfg = yaml.safe_load(open(ap.parse_args().config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    W = [w for w in make_worlds(cfg["n_worlds"], cfg["seed"]) if w["split"] in cfg["splits"]]
    log(f"[compl] {len(W)} world variants")
    msgs = {}
    for m in cfg["models"]:                      # pass 1: A's summaries of its half
        p = os.path.join(run, f"msgs_{m}.json")
        if os.path.exists(p):
            msgs[m] = json.load(open(p)); continue
        model, tok = models.load(m); dev = next(model.parameters()).device
        out = []
        for w in W:
            s = summary(model, tok, w, dev)
            out.append(dict(world=w["world"], flipped=w["flipped"], match=w["match"], msg=s, has_obj=w["obj"].split()[-1] in s))
        dump(out, p); msgs[m] = out
        log(f"[compl] {m} summaries: has_obj {np.mean([o['has_obj'] for o in out]):.2f}; e.g. {out[0]['msg']!r}")
        del model
    for B in cfg["models"]:                      # pass 2: every model as B
        p = os.path.join(run, f"B_{B}.json")
        if os.path.exists(p):
            continue
        t0 = time.time(); model, tok = models.load(B); dev = next(model.parameters()).device
        rows = []
        for k, w in enumerate(W):
            C = contexts(w)
            for A in cfg["models"]:
                C[f"msg_{A}"] = f"{w['pieces']['E']} {w['pieces']['U']}{SAY}{msgs[A][k]['msg']}"
            names = list(C)
            vals = margin(model, tok, [C[n] for n in names], w, dev)
            rows.append(dict(world=w["world"], flipped=w["flipped"], match=w["match"], split=w["split"], m=dict(zip(names, vals))))
        dump(rows, p); log(f"[compl] B={B} done in {time.time() - t0:.0f}s")
        del model
    log("[compl] done")


if __name__ == "__main__":
    main()
