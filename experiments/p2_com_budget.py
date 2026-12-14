"""COM-1 (D-036 item 3): information per position. Can ONE transplanted state carry more than one word of text?
FINDINGS 2026-12-14 COM-1 expectations.

Sender sentence: "There is a {colour} {material} {noun}."  (invented nouns; 8 colours x 8 materials)
Receiver questions (8-way full-string candidates):
  colour   "<ctx> Question: What colour is the {noun}? Answer: It is"            -> " red" ...
  material "<ctx> Question: What is the {noun} made of? Answer: It is made of"   -> " wood" ...
Channels (receiver context <ctx>):
  none     "There is a {noun}."                                   (floor)
  text1c   "There is a {colour} {noun}."   text1m  "There is a {material} {noun}."   (one extra word)
  text2    "There is a {colour} {material} {noun}."               (two extra words; ceiling)
  struct   "There is a {noun} (colour: {c}; material: {m})."      (structured record)
  lat_*    "There is a {noun}." with the noun's LAST token state replaced at layer round(f L) by
             self   the receiver's own state of that token in the sender sentence
             cross  a sender model's state, mapped by ridge (fit on TRAIN nouns' sentences, word-final tokens)
             wrong  self state from the same noun with a different colour AND material (control)
             noise  the receiver's own base state + norm-matched Gaussian noise (|self - base| per item)
Stored: the index of the top candidate per question (gold indices c, m; the wrong control's own indices wronggold).
Info score per attribute: (acc - 1/8) / (acc_text2 - 1/8); channel info = mean of the two attributes.

    python3 -m experiments.p2_com_budget --stage donor     (every model: states for map fit and eval)
    python3 -m experiments.p2_com_budget --stage recipient (every model as receiver)
"""
import argparse
import contextlib
import os
import time

import numpy as np
import torch
import yaml

from experiments.p2_stitch import layer_for
from lab import models
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
COLOURS = ["red", "blue", "green", "yellow", "black", "white", "purple", "orange"]
MATS = [("wooden", "wood"), ("metal", "metal"), ("glass", "glass"), ("stone", "stone"), ("paper", "paper"),
        ("plastic", "plastic"), ("rubber", "rubber"), ("leather", "leather")]
NOUNS = ["zorb", "blicket", "daxel", "wug", "fepple", "tomak", "kivet", "larnin", "gopple", "snarg", "trell", "mibbit",
         "plonk", "vesh", "quorp", "dribble", "yuttle", "brisk", "glonn", "harvel", "jemmet", "kroll", "lumbit", "narf",
         "oskel", "pindle", "rasket", "slib", "tunder", "vorple", "wimset", "zabble", "crunt", "doffin", "frelt", "gimbel",
         "hosk", "jibbet", "kester", "mordle"]


def stimuli(seed):
    rng = np.random.default_rng(seed)
    nouns = list(rng.permutation(NOUNS)); train, ev = nouns[:28], nouns[28:]
    fit = [(n, int(rng.integers(8)), int(rng.integers(8))) for n in train for _ in range(20)]
    items = [(n, int(rng.integers(8)), int(rng.integers(8))) for n in ev for _ in range(16)]
    wrong = [((c + 1 + int(rng.integers(7))) % 8, (mm + 1 + int(rng.integers(7))) % 8) for (_, c, mm) in items]
    return fit, items, wrong


sent = lambda n, c, m: f"There is a {COLOURS[c]} {MATS[m][0]} {n}."


def noun_last(tok, text, noun):
    enc = tok(text, return_offsets_mapping=True)
    end = text.rindex(noun) + len(noun) - 1
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if a <= end < b:
            return i, enc["input_ids"]
    raise ValueError(text)


@torch.no_grad()
def states_at(model, ids, pos, layers):
    hs = model.base_model(input_ids=torch.tensor([ids], device=next(model.parameters()).device), output_hidden_states=True).hidden_states
    return {l: hs[l][0, pos].float().cpu().numpy() for l in layers}


@contextlib.contextmanager
def replace_at(model, layer, pos, vec):
    mod = models.hook_module(model, layer)
    v = torch.tensor(np.asarray(vec), dtype=torch.float32)

    def hook(module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        hs = hs.clone(); hs[0, pos] = v.to(hs.dtype).to(hs.device)
        return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs
    h = mod.register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


def fit_map(X, Y, lam):
    X, Y = X.astype(np.float64), Y.astype(np.float64)
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my; G = Xc.T @ Xc
    W = np.linalg.solve(G + lam * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), Xc.T @ Yc)
    return lambda Z: (np.asarray(Z, np.float64) - mx) @ W + my


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_com_budget.yaml")
    ap.add_argument("--stage", choices=["donor", "recipient"], required=True)
    ap.add_argument("--only", default=None, help="recipient stage: comma-separated subset of models to run (2026-12-14: split across machines)")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    fit, items, wrong = stimuli(cfg["seed"])
    items, wrong = items[: cfg.get("n_eval", len(items))], wrong[: cfg.get("n_eval", len(items))]  # smoke runs
    for m in cfg["models"]:
        if a.stage == "recipient" and a.only and m not in a.only.split(","):
            continue
        t0 = time.time()
        if a.stage == "donor":
            out = os.path.join(run, f"donor_{m}.npz")
            if os.path.exists(out):
                continue
            model, tok = models.load(m); L = models.n_layers(model); lays = [layer_for(L, f) for f in cfg["fracs"]]
            F = {l: [] for l in lays}; E = {l: [] for l in lays}
            for (n, c, mm), dst in [(x, F) for x in fit] + [(x, E) for x in items]:
                p, ids = noun_last(tok, sent(n, c, mm), n); s = states_at(model, ids, p, lays)
                for l in lays:
                    dst[l].append(s[l])
            np.savez(out, **{f"fit_{i}": np.stack(F[l]) for i, l in enumerate(lays)}, **{f"ev_{i}": np.stack(E[l]) for i, l in enumerate(lays)})
            log(f"[com] donor {m} ({time.time() - t0:.0f}s)")
            del model
            continue
        out = os.path.join(run, f"{m}.json")
        if os.path.exists(out):
            continue
        model, tok = models.load(m); dev = next(model.parameters()).device; L = models.n_layers(model)
        lays = [layer_for(L, f) for f in cfg["fracs"]]
        own = np.load(os.path.join(run, f"donor_{m}.npz"))
        maps = {}
        for snd in cfg["models"]:
            if snd == m:
                continue
            D = np.load(os.path.join(run, f"donor_{snd}.npz"))
            maps[snd] = [(fit_map(D[f"fit_{i}"], own[f"fit_{i}"], cfg["ridge"]), D[f"ev_{i}"]) for i in range(len(lays))]

        def score(ctx, noun, q, cands, patch=None):
            p_ids = models.encode(tok, ctx + q); res = []
            for c in cands:
                ci = tok(c, add_special_tokens=False)["input_ids"]
                x = torch.tensor([p_ids + ci], device=dev)
                cm = replace_at(model, *patch) if patch else contextlib.nullcontext()
                with cm:
                    lp = torch.log_softmax(model(x).logits[0, len(p_ids) - 1:-1].float(), -1)
                res.append(float(sum(lp[k, t] for k, t in enumerate(ci))))
            return int(np.argmax(res))
        rows = []
        rng = np.random.default_rng(cfg["seed"] + 7)
        for k, (n, c, mm) in enumerate(items):
            Q = {"colour": (f" Question: What colour is the {n}? Answer: It is", [" " + x for x in COLOURS], c),
                 "material": (f" Question: What is the {n} made of? Answer: It is made of", [" " + x[1] for x in MATS], mm)}
            base = f"There is a {n}."
            ctxs = {"none": base, "text1c": f"There is a {COLOURS[c]} {n}.", "text1m": f"There is a {MATS[mm][0]} {n}.",
                    "text2": sent(n, c, mm), "struct": f"There is a {n} (colour: {COLOURS[c]}; material: {MATS[mm][1]})."}
            pb, ids_b = noun_last(tok, base, n)
            sb = states_at(model, ids_b, pb, lays)
            wc, wm = wrong[k]
            pw, ids_w = noun_last(tok, sent(n, wc, wm), n); sw = states_at(model, ids_w, pw, lays)
            row = dict(noun=n, c=c, m=mm)
            for att, (q, cands, gold) in Q.items():
                for ch, ctx in ctxs.items():
                    row[f"{ch}|{att}"] = score(ctx, n, q, cands)
                for i, (f, l) in enumerate(zip(cfg["fracs"], lays)):
                    selfv = own[f"ev_{i}"][k]
                    nz = rng.standard_normal(selfv.shape); nz *= np.linalg.norm(selfv - sb[l]) / np.linalg.norm(nz)
                    pv = {"self": selfv, "wrong": sw[l], "noise": sb[l] + nz}
                    for snd, mp in maps.items():
                        pv[f"cross_{snd}"] = mp[i][0](mp[i][1][k][None])[0]
                    for nm, v in pv.items():
                        row[f"lat_{nm}@{f}|{att}"] = score(base, n, q, cands, patch=(l, pb, v))
                row[f"wronggold|{att}"] = (wc if att == "colour" else wm)
            rows.append(row)
            if (k + 1) % 32 == 0:
                log(f"[com] {m} {k + 1}/{len(items)} ({time.time() - t0:.0f}s)")
        dump(dict(model=m, L=L, rows=rows), out)
        del model
    log(f"[com] {a.stage} done")


if __name__ == "__main__":
    main()
