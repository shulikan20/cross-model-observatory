"""COM-2b (D-042 item 5): COM-2's latent channel with the sender state taken at a DIFFERENT depth than the receiver
layer it is written into (phase 1 found deep donor -> shallow recipient offsets). Run once; stopping rule in FINDINGS
2026-12-15 "Pre-registration: COM-2b". Reuses COM-2's donor states (runs/p2-com2/donor_*.npz, fracs 0.25/0.5/0.75).

Pairs (sender frac -> receiver frac): all 6 off-diagonal pairs. Senders: self (the receiver's own sentence-final state
at the sender depth), wrong (same, other attributes), cross (one cross-family sender through a ridge map fit from its
sender-depth fit states to the receiver's receiver-depth fit states), noise (receiver base + norm-matched noise,
|self - base|). Positions last / ctxend; modes replace / mean. Readout as COM-2.

    python3 -m experiments.p2_com2b
"""
import argparse
import contextlib
import os
import time

import numpy as np
import torch
import yaml

from experiments.p2_com2 import patch_at, states
from experiments.p2_com_budget import COLOURS, MATS, fit_map, sent, stimuli
from experiments.p2_stitch import layer_for
from lab import models
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_com2b.yaml")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    src = os.path.join(ROOT, "runs", cfg["donor_run"])
    fit, items, wrong = stimuli(cfg["seed"])
    items = items[: cfg["n_eval"]]
    fr = cfg["fracs"]
    pairs = [(i, j) for i in range(len(fr)) for j in range(len(fr)) if i != j]
    for m, snd in cfg["receivers"].items():
        out = os.path.join(run, f"{m}.json")
        if os.path.exists(out):
            continue
        t0 = time.time()
        model, tok = models.load(m); dev = next(model.parameters()).device; L = models.n_layers(model)
        lays = [layer_for(L, f) for f in fr]
        own = np.load(os.path.join(src, f"donor_{m}.npz")); D = np.load(os.path.join(src, f"donor_{snd}.npz"))
        cross = {(i, j): fit_map(D[f"fit_{i}"], own[f"fit_{j}"], cfg["ridge"])(D[f"ev_{i}"]) for i, j in pairs}
        cand_ids = {"colour": [tok(" " + x, add_special_tokens=False)["input_ids"][0] for x in COLOURS],
                    "material": [tok(" " + x[1], add_special_tokens=False)["input_ids"][0] for x in MATS]}

        def answer(ids, att, patch=None):
            cm = patch_at(model, *patch) if patch else contextlib.nullcontext()
            with cm:
                lg = model(torch.tensor([ids], device=dev)).logits[0, -1].float()
            return int(torch.argmax(lg[cand_ids[att]]))
        rng = np.random.default_rng(cfg["seed"] + 13)
        rows = []
        for k, (n, c, mm) in enumerate(items):
            Q = {"colour": f" Question: What colour is the {n}? Answer: It is",
                 "material": f" Question: What is the {n} made of? Answer: It is made of"}
            base = f"There is a {n}."
            row = dict(noun=n, c=c, m=mm, wc=wrong[k][0], wm=wrong[k][1])
            for att, q in Q.items():
                row[f"text2|{att}"] = answer(models.encode(tok, sent(n, c, mm) + q), att)
                row[f"none|{att}"] = answer(models.encode(tok, base + q), att)
                ids = models.encode(tok, base + q)
                pctx = len(models.encode(tok, base)) - 1
                bs = states(model, ids, [pctx, len(ids) - 1], lays)
                for i, j in pairs:
                    selfv = own[f"ev_{i}"][k]
                    vecs = {"self": selfv, "wrong": own[f"wr_{i}"][k], "cross": cross[(i, j)][k]}
                    for pname, pidx, jj in (("ctxend", pctx, 0), ("last", len(ids) - 1, 1)):
                        r = bs[lays[j]][jj]
                        nz = rng.standard_normal(r.shape); nz *= np.linalg.norm(selfv - r) / np.linalg.norm(nz)
                        for mode in cfg["modes"]:
                            for nm, v in dict(vecs, noise=r + nz).items():
                                row[f"{nm}@{fr[i]}>{fr[j]}|{pname}|{mode}|{att}"] = answer(ids, att, (lays[j], pidx, v, mode))
            rows.append(row)
            if (k + 1) % 16 == 0:
                log(f"[com2b] {m} {k + 1}/{len(items)} ({time.time() - t0:.0f}s)")
        dump(dict(model=m, L=L, sender=snd, rows=rows), out)
        log(f"[com2b] {m} done ({time.time() - t0:.0f}s)")
        del model
    log("[com2b] done")


if __name__ == "__main__":
    main()
