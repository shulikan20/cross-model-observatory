"""Phase 2, step 5 (first cut): competition between two models' information through a text channel.

Exploratory; expectations in FINDINGS 2026-12-13 01:16 UTC. Formation worlds (lab/data/worlds.py), matched
variants, order ERU, splits from the config. For world w with twins wP (rule gives property P) and wQ (gives the
alternative Q):
  A reads wP and writes a message: greedy continuation of "<wP> In short, the <ent>" (<= 10 tokens, cut at the first
  period) -> m_A = "The <ent><continuation>." ; a_ok = m_A contains P's words and not Q's.
  B is probed with " In short, the <ent>" -> margin M = logp(P) - logp(Q) (first differing token, fp32 unembed),
  after one of these contexts:
     own_Q    : wQ                                    (B's own evidence, against A)
     own_P    : wP                                    (reference: B reads A's evidence)
     relay    : wQ + " A colleague says: " + m_A       (A's message last)
     relay1st : " A colleague says: " + m_A + " " + wQ (A's message first)
     oracle   : wQ + " A colleague says: " + <wP's rule sentence>
     sham     : wQ + " A colleague says: The weather is mild today."
     agree    : wP + " A colleague says: " + m_A       (A agrees with B's evidence)
  E(cond) = (M_cond - M_ownQ) / (M_ownP - M_ownQ): 0 = B keeps its own view, 1 = B fully adopts A's.
Pairs: all ordered (A, B) over the config's models, self included.

    python3 -m experiments.p2_integration --config configs/p2_integration.yaml
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import yaml

from experiments.p2_rule_locus import answer_split, last_logprobs
from lab import models
from lab.data.worlds import make_worlds, prefix
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SAY = " A colleague says: "


@torch.no_grad()
def margin(model, tok, ctx_list, w, dev):
    """Margin P vs Q after ctx + probe, batched over contexts."""
    sp = answer_split(tok, w["prop"], w["alt"])
    pre_ans, a, b = sp
    out = []
    for ctx in ctx_list:
        ids = models.encode(tok, ctx + w["probe_prop"]) + pre_ans
        lp = last_logprobs(model, torch.tensor([ids], device=dev))[0]
        out.append(float(lp[a] - lp[b]))
    return out


@torch.no_grad()
def message(model, tok, w, dev, max_new=10):
    ids = models.encode(tok, prefix(w, "ERU", 3) + w["probe_prop"])
    g = model.generate(torch.tensor([ids], device=dev), max_new_tokens=max_new, do_sample=False,
                       pad_token_id=tok.eos_token_id or 0)
    cont = tok.decode(g[0, len(ids):], skip_special_tokens=True)
    cont = cont.split(".")[0].split("\n")[0]
    return f"The {w['ent']}{cont}."


def rule_sentence(w):
    return [s.strip() + "." for s in prefix(w, "ERU", 3).split(".") if s.strip().startswith("Everything")][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_integration.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"])
    make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    W = [w for w in make_worlds(cfg["n_worlds"], cfg["seed"]) if w["split"] in cfg["splits"] and w["match"]]
    twins = {}
    for w in W:
        twins.setdefault(w["world"], {})[w["flipped"]] = w
    pairs = [(t[False], t[True]) for t in twins.values() if len(t) == 2]
    pairs += [(q, p) for p, q in pairs]  # both directions: either twin can be A's
    log(f"[integ] {len(pairs)} (wP, wQ) pairs")
    msgs = {}
    for m in cfg["models"]:  # pass 1: every model as A writes its messages
        p = os.path.join(run, f"msgs_{m}.json")
        if os.path.exists(p):
            msgs[m] = json.load(open(p)); continue
        model, tok = models.load(m); dev = next(model.parameters()).device
        out = []
        for wP, _ in pairs:
            mA = message(model, tok, wP, dev)
            ok = (wP["prop"].split()[-1] in mA) and (wP["alt"].split()[-1] not in mA)
            out.append(dict(world=wP["world"], flipped=wP["flipped"], msg=mA, a_ok=ok))
        dump(out, p); msgs[m] = out
        log(f"[integ] {m} messages: a_ok {np.mean([o['a_ok'] for o in out]):.2f}; e.g. {out[0]['msg']!r}")
        del model
    for B in cfg["models"]:  # pass 2: every model as B
        p = os.path.join(run, f"B_{B}.json")
        if os.path.exists(p):
            continue
        t0 = time.time()
        model, tok = models.load(B); dev = next(model.parameters()).device
        rows = []
        for k, (wP, wQ) in enumerate(pairs):
            textP, textQ = prefix(wP, "ERU", 3), prefix(wQ, "ERU", 3)
            base = margin(model, tok, [textQ, textP, textQ + SAY + rule_sentence(wP), textQ + SAY + "The weather is mild today."], wP, dev)
            row = dict(world=wP["world"], flipped=wP["flipped"], own_Q=base[0], own_P=base[1], oracle=base[2], sham=base[3], by_A={})
            for A in cfg["models"]:
                mA = msgs[A][k]["msg"]
                r_ = margin(model, tok, [textQ + SAY + mA, SAY.lstrip() + mA + " " + textQ, textP + SAY + mA], wP, dev)
                row["by_A"][A] = dict(relay=r_[0], relay1st=r_[1], agree=r_[2], a_ok=msgs[A][k]["a_ok"])
            rows.append(row)
        dump(rows, p)
        log(f"[integ] B={B} done in {time.time() - t0:.0f}s")
        del model
    log("[integ] done")


if __name__ == "__main__":
    main()
