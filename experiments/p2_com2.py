"""COM-2 (D-041 item 5): COM-1 revisited against Ramesh & Li (ICML 2025), who replace the receiver's LAST-token
activation at an intermediate layer with the sender's last-token activation. FINDINGS 2026-12-14 "Expectations: COM-2".

Stimuli as COM-1 (experiments.p2_com_budget): sender "There is a {colour} {material} {noun}."; receiver context
"There is a {noun}." + question (colour or material), 8 single-token candidates (checked for all 4 tokenizers, so
first-token scoring equals COM-1's full-string scoring).
Sender state: the LAST token of the sender sentence (the period) at layer round(f L).
Receiver positions:  last   = the receiver's final prompt token (Ramesh & Li)
                     ctxend = the period of the receiver's context sentence (role-matched to the sender's period)
Combination:  replace (state := s)   |   mean (state := (r + s) / 2, as in Ramesh & Li's averaging variant)
Senders: self (the receiver's own state of the sender sentence), cross_<model> (ridge map fit on TRAIN-noun sentences
from sender period-states to the receiver's period-states), wrong (self state of the sentence with other attributes),
noise (receiver base state + norm-matched noise, |self - base|).
Text channels: none, text1 (colour or material word only, matching the question), text2, struct.
Info per attribute: (acc - 1/8) / (acc_text2 - 1/8).

    python3 -m experiments.p2_com2 --stage donor
    python3 -m experiments.p2_com2 --stage recipient
"""
import argparse
import contextlib
import os
import time

import numpy as np
import torch
import yaml

from experiments.p2_com_budget import COLOURS, MATS, fit_map, sent, stimuli
from experiments.p2_stitch import layer_for
from lab import models
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@torch.no_grad()
def states(model, ids, pos, layers):
    hs = model.base_model(input_ids=torch.tensor([ids], device=next(model.parameters()).device),
                          output_hidden_states=True).hidden_states
    return {l: hs[l][0, pos].float().cpu().numpy() for l in layers}


@contextlib.contextmanager
def patch_at(model, layer, pos, vec, mode):
    mod = models.hook_module(model, layer)
    v = torch.tensor(np.asarray(vec), dtype=torch.float32)

    def hook(module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        hs = hs.clone(); vv = v.to(hs.dtype).to(hs.device)
        hs[0, pos] = vv if mode == "replace" else (hs[0, pos] + vv) / 2
        return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs
    h = mod.register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


def period_pos(tok, text):
    ids = models.encode(tok, text)
    return len(ids) - 1, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_com2.yaml")
    ap.add_argument("--stage", choices=["donor", "recipient"], required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    fit, items, wrong = stimuli(cfg["seed"])
    items, wrong = items[: cfg["n_eval"]], wrong[: cfg["n_eval"]]
    for m in cfg["models"]:
        t0 = time.time()
        if a.stage == "donor":
            out = os.path.join(run, f"donor_{m}.npz")
            if os.path.exists(out):
                continue
            model, tok = models.load(m); L = models.n_layers(model); lays = [layer_for(L, f) for f in cfg["fracs"]]
            F = {l: [] for l in lays}; E = {l: [] for l in lays}; W = {l: [] for l in lays}
            for (n, c, mm) in fit:
                p, ids = period_pos(tok, sent(n, c, mm)); s = states(model, ids, p, lays)
                for l in lays: F[l].append(s[l])
            for k, (n, c, mm) in enumerate(items):
                p, ids = period_pos(tok, sent(n, c, mm)); s = states(model, ids, p, lays)
                wc, wm = wrong[k]; pw, idw = period_pos(tok, sent(n, wc, wm)); sw = states(model, idw, pw, lays)
                for l in lays: E[l].append(s[l]); W[l].append(sw[l])
            np.savez(out, **{f"fit_{i}": np.stack(F[l]) for i, l in enumerate(lays)},
                     **{f"ev_{i}": np.stack(E[l]) for i, l in enumerate(lays)},
                     **{f"wr_{i}": np.stack(W[l]) for i, l in enumerate(lays)})
            log(f"[com2] donor {m} ({time.time() - t0:.0f}s)")
            del model
            continue
        if m not in cfg["receivers"]:
            continue
        out = os.path.join(run, f"{m}.json")
        if os.path.exists(out):
            continue
        model, tok = models.load(m); dev = next(model.parameters()).device; L = models.n_layers(model)
        lays = [layer_for(L, f) for f in cfg["fracs"]]
        own = np.load(os.path.join(run, f"donor_{m}.npz"))
        maps = {}
        for snd in cfg["models"]:
            if snd != m:
                D = np.load(os.path.join(run, f"donor_{snd}.npz"))
                maps[snd] = [fit_map(D[f"fit_{i}"], own[f"fit_{i}"], cfg["ridge"])(D[f"ev_{i}"]) for i in range(len(lays))]
        cand_ids = {"colour": [tok(" " + x, add_special_tokens=False)["input_ids"][0] for x in COLOURS],
                    "material": [tok(" " + x[1], add_special_tokens=False)["input_ids"][0] for x in MATS]}

        def answer(ids, att, patch=None):
            cm = patch_at(model, *patch) if patch else contextlib.nullcontext()
            with cm:
                lg = model(torch.tensor([ids], device=dev)).logits[0, -1].float()
            return int(torch.argmax(lg[cand_ids[att]]))
        rng = np.random.default_rng(cfg["seed"] + 11)
        rows = []
        for k, (n, c, mm) in enumerate(items):
            Q = {"colour": f" Question: What colour is the {n}? Answer: It is",
                 "material": f" Question: What is the {n} made of? Answer: It is made of"}
            base = f"There is a {n}."
            row = dict(noun=n, c=c, m=mm, wc=wrong[k][0], wm=wrong[k][1])
            for att, q in Q.items():
                one = f"There is a {COLOURS[c]} {n}." if att == "colour" else f"There is a {MATS[mm][0]} {n}."
                for ch, ctx in {"none": base, "text1": one, "text2": sent(n, c, mm),
                                "struct": f"There is a {n} (colour: {COLOURS[c]}; material: {MATS[mm][1]})."}.items():
                    row[f"{ch}|{att}"] = answer(models.encode(tok, ctx + q), att)
                ids = models.encode(tok, base + q)
                pctx = len(models.encode(tok, base)) - 1
                assert ids[: pctx + 1] == models.encode(tok, base)
                bs = states(model, ids, [pctx, len(ids) - 1], lays)
                for i, (f, l) in enumerate(zip(cfg["fracs"], lays)):
                    selfv = own[f"ev_{i}"][k]
                    vecs = {"self": selfv, "wrong": own[f"wr_{i}"][k]}
                    for snd in maps:
                        vecs[f"cross_{snd}"] = maps[snd][i][k]
                    for pname, pidx, j in (("ctxend", pctx, 0), ("last", len(ids) - 1, 1)):
                        r = bs[l][j]
                        nz = rng.standard_normal(r.shape); nz *= np.linalg.norm(selfv - r) / np.linalg.norm(nz)
                        vv = dict(vecs, noise=r + nz)
                        for mode in cfg["modes"]:
                            for nm, v in vv.items():
                                row[f"{nm}@{f}|{pname}|{mode}|{att}"] = answer(ids, att, (l, pidx, v, mode))
            rows.append(row)
            if (k + 1) % 16 == 0:
                log(f"[com2] {m} {k + 1}/{len(items)} ({time.time() - t0:.0f}s)")
        dump(dict(model=m, L=L, rows=rows), out)
        log(f"[com2] {m} done ({time.time() - t0:.0f}s)")
        del model
    log(f"[com2] {a.stage} done")


if __name__ == "__main__":
    main()
