"""Step 4: formation of representations as information arrives piece by piece (phase 2, section B).

For each synthetic world (lab/data/worlds.py) and each of the 6 orders of its pieces E (entity),
R (relation), U (rule), we run the text after 0, 1, 2 and 3 pieces followed by a probe
" In short, the {ent}" and record, at every layer:
  - h_ent:  the state at the entity's last token inside the probe (a fresh mention: in a causal model the
            states of EARLIER positions never change when text is appended, so 'reorganisation' can only
            show at new positions - this is the measurement point);
  - h_last: the state at the probe's last position (where the next word is predicted).
Behaviour: margin log p(prop) - log p(alt) at the probe (rule applied?), and log p(obj) after the
relation probe " In short, the {ent} {rel}" (relation preserved after the rule arrives?).

Saved: states (float16) for the analysis script, margins, and per-layer summaries.

    python3 -m experiments.p2_formation --config configs/p2_formation.yaml [--models a,b] [--limit N]
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import yaml

from experiments.p2_rule_locus import answer_split, w32
from lab import models
from lab.data.worlds import ORDERS, make_worlds, prefix
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def ent_last_token(tok, text, ent):
    """Index of the token holding the last character of the LAST occurrence of `ent` in `text`."""
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    end = text.rfind(ent) + len(ent) - 1
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if a <= end < b:
            return i, len(enc["input_ids"])
    raise ValueError(text)


@torch.no_grad()
def run_model(name, worlds, cfg, log):
    model, tok = models.load(name)
    dev = next(model.parameters()).device
    L = models.n_layers(model)
    W = w32(model)
    jobs = []  # (world index, order index, stage)
    for wi in range(len(worlds)):
        for oi, order in enumerate(ORDERS):
            for st in range(4):
                if st == 0 and oi > 0:
                    continue  # stage 0 is the same for all orders
                jobs.append((wi, oi, st))
    H_ent = np.zeros((len(jobs), L + 1, model.config.hidden_size), np.float16)
    H_last = np.zeros_like(H_ent)
    margin = np.zeros(len(jobs)); rel_lp = np.zeros(len(jobs))
    bs = cfg["batch_size"]
    for b0 in range(0, len(jobs), bs):
        chunk = jobs[b0: b0 + bs]
        texts, rtexts, epos, targets, robj = [], [], [], [], []
        for wi, oi, st in chunk:
            w = worlds[wi]
            pre = prefix(w, ORDERS[oi], st)
            t = (pre + w["probe_prop"]) if pre else w["probe_prop"].lstrip()
            sp = answer_split(tok, w["prop"], w["alt"])
            assert sp is not None
            pre_ans, a, b = sp
            ids = models.encode(tok, t)
            i_ent, n = ent_last_token(tok, t, w["ent"])
            epos.append(len(ids) - n + i_ent)
            texts.append(ids + pre_ans); targets.append((a, b))
            rt = (pre + w["probe_rel"]) if pre else w["probe_rel"].lstrip()
            rids = models.encode(tok, rt)
            o = tok(" " + w["obj"], add_special_tokens=False)["input_ids"]
            rtexts.append(rids + o); robj.append(o)
        # main probe: states + margin (right padding; positions unaffected in a causal model)
        T = max(map(len, texts))
        ids = torch.full((len(texts), T), tok.pad_token_id or 0, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for k, s in enumerate(texts):
            ids[k, :len(s)] = torch.tensor(s); mask[k, :len(s)] = 1
        out = model.base_model(input_ids=ids.to(dev), attention_mask=mask.to(dev), output_hidden_states=True)
        last = torch.tensor([len(s) - 1 for s in texts], device=dev)
        ar = torch.arange(len(texts), device=dev)
        for l, h in enumerate(out.hidden_states):
            H_ent[b0: b0 + len(chunk), l] = h[ar, torch.tensor(epos, device=dev)].float().cpu().numpy()
            H_last[b0: b0 + len(chunk), l] = h[ar, last].float().cpu().numpy()
        lp = torch.log_softmax(out.last_hidden_state[ar, last].float() @ W.T, -1)
        for k, (a, b) in enumerate(targets):
            margin[b0 + k] = float(lp[k, a] - lp[k, b])
        # relation probe: summed log-prob of the object's tokens
        T = max(map(len, rtexts))
        ids = torch.full((len(rtexts), T), tok.pad_token_id or 0, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for k, s in enumerate(rtexts):
            ids[k, :len(s)] = torch.tensor(s); mask[k, :len(s)] = 1
        hs = model.base_model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).last_hidden_state.float()
        for k, (s, o) in enumerate(zip(rtexts, robj)):
            n0 = len(s) - len(o)
            lpr = torch.log_softmax(hs[k, n0 - 1: len(s) - 1] @ W.T, -1)
            rel_lp[b0 + k] = float(lpr.gather(1, torch.tensor(o, device=dev)[:, None]).sum())
        if (b0 // bs) % 10 == 0:
            log(f"[formation] {name} {b0 + len(chunk)}/{len(jobs)}")
    del model
    return dict(jobs=np.array(jobs), H_ent=H_ent, H_last=H_last, margin=margin, rel_lp=rel_lp, L=L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_formation.yaml")
    ap.add_argument("--models", default=None)
    ap.add_argument("--limit", type=int, default=None, help="debug: number of worlds (x2 twins)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.models:
        cfg["models"] = a.models.split(",")
    run = os.path.join(ROOT, "runs", cfg["name"] + ("-debug" if a.limit else ""))
    make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    worlds = [w for w in make_worlds(cfg["n_worlds"], cfg["seed"]) if w["split"] in cfg["splits"]]
    if a.limit:
        worlds = [w for w in worlds if w["world"] < a.limit]
    dump(dict(worlds=worlds, orders=["".join(o) for o in ORDERS]), os.path.join(run, "worlds.json"))
    cache = os.path.join(ROOT, "cache", cfg["name"] + ("-debug" if a.limit else ""))
    os.makedirs(cache, exist_ok=True)
    for m in cfg["models"]:
        path = os.path.join(run, f"{m.replace(':', '_')}_behaviour.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        r = run_model(m, worlds, cfg, log)
        np.savez(os.path.join(cache, f"{m.replace(':', '_')}.npz"), jobs=r["jobs"], H_ent=r["H_ent"], H_last=r["H_last"])
        dump(dict(model=m, L=r["L"], jobs=r["jobs"].tolist(), margin=r["margin"].tolist(), rel_lp=r["rel_lp"].tolist()), path)
        log(f"[formation] {m} done in {time.time() - t0:.0f}s")
