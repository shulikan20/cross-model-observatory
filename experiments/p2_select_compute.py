"""SC-1: does a repairing band carry WHICH RULE (selection) or THE RESULT (computation)? (D-036 item 4; FINDINGS
2026-12-14 SC-1 expectations, H-064). Follows Dyn-4b, whose donors had the recipient's own operands.

Rules S = maxmin (stated last, captures), T = opswap (queried); library symbols; T's wording alternates clean/flipped.
Recipient (x, y). Donor: the T-only context with DIFFERENT operands (x', y'), chosen so that all six candidate values differ.
Settings:
  cap    recipient = T rule + S rule + " So x sT y ="     (captured; Dyn-4b repair setting)
  plain  recipient = T rule + " So x sT y ="              (no capture; reference for where the result travels)
Conditions per band (eighths, plus all): attn or MLP outputs from the donor, at
  q     the question's positions plus continuation positions (as Dyn-4b)
  post  only positions from the final "=" on (after the operands) plus continuation positions
Readout: softmax over six full answers: T(x,y), Tflip(x,y), S-max(x,y), S-min(x,y), T(x',y'), Tflip(x',y').
  R = share of the recipient's own T answers (rule restored, own operands); D = share of the donor's T answers (result moved).
"""
import argparse
import os
import time

import numpy as np
import torch
import yaml

from experiments.p2_dyn_conflict import SPEC
from experiments.p2_kv_locus import comps
from lab import models
from lab.data.rules import _split
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_select_compute.yaml")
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
        model, tok = models.load(m); dev = next(model.parameters()).device; L = models.n_layers(model)
        nb = cfg["n_bands"]
        bands = {f"b{j}": list(range(round(j * L / nb), round((j + 1) * L / nb))) for j in range(nb)}
        bands["all"] = list(range(L))

        def run_lp(prompt_ids, cont_ids, capture=None, patch=None):
            out, hs = {}, []
            for (i, nm), P in (capture or {}).items():
                def hk(mod, inp, o, key=(i, nm), P=P):
                    out[key] = o[0, P].float().cpu().numpy().astype(np.float64)
                hs.append(comps(model, i)[nm].register_forward_hook(hk))
            for (i, nm), (P, V) in (patch or {}).items():
                t = torch.tensor(V, dtype=torch.float32, device=dev)

                def hk(mod, inp, o, P=P, t=t):
                    o = o.clone(); o[0, P] = t.to(o.dtype); return o
                hs.append(comps(model, i)[nm].register_forward_hook(hk))
            try:
                ids = prompt_ids + cont_ids
                lp = torch.log_softmax(model(torch.tensor([ids], device=dev)).logits[0, len(prompt_ids) - 1:-1].float(), -1)
                s = float(sum(lp[k, t] for k, t in enumerate(cont_ids)))
            finally:
                for h in hs:
                    h.remove()
            return s, out
        S, T = SPEC[cfg["S"]], SPEC[cfg["T"]]
        sT, sS = T[1], S[1]
        sp = _split([(x, y) for x in range(1, 10) for y in range(1, 10)], cfg["seed"] + T[2])
        vals = lambda x, y: [T[3](x, y), T[4](x, y), S[3](x, y), S[4](x, y)]
        pool = [(x, y) for (x, y) in sp[cfg.get("eval_split", "val")] if len(set(vals(x, y))) == 4]
        rng = np.random.default_rng(cfg["seed"])
        rows = []
        for it in range(cfg["n_items"]):
            x, y = pool[it % len(pool)]
            for _ in range(500):
                x2, y2 = pool[rng.integers(len(pool))]
                six = vals(x, y) + [T[3](x2, y2), T[4](x2, y2)]
                if len(set(six)) == 6:
                    break
            else:
                raise RuntimeError("no donor operands")
            v = "c" if it % 2 == 0 else "f"
            tw = T[5] if v == "c" else T[6]
            sent = lambda s, w: f"In Zeta arithmetic, a {s} b means {w}."
            tctx, sctx = sent(sT, tw), sent(sS, S[5])
            q, q2 = f" So {x} {sT} {y} =", f" So {x2} {sT} {y2} ="
            cands = [" " + str(c) for c in six]
            cid = [tok(c, add_special_tokens=False)["input_ids"] for c in cands]
            ids = {"cap": models.encode(tok, tctx + " " + sctx + q), "plain": models.encode(tok, tctx + q),
                   "don": models.encode(tok, tctx + q2)}
            nq = len(ids["plain"]) - len(models.encode(tok, tctx))
            assert len(ids["don"]) - len(models.encode(tok, tctx)) == nq, "donor question length differs"
            row = dict(ab=(x, y), ab2=(x2, y2), v=v, cands=cands)
            sc = {}
            for ci in cid:
                P = {k: {"q": list(range(len(i) - nq, len(i) + len(ci) - 1)),
                         "post": list(range(len(i) - 1, len(i) + len(ci) - 1))} for k, i in ids.items()}
                cap = {(i, nm): P["don"]["q"] for i in range(L) for nm in ("attn", "mlp")}
                _, D = run_lp(ids["don"], ci, capture=cap)
                for setting in ("cap", "plain"):
                    sc.setdefault(f"{setting}|base", []).append(run_lp(ids[setting], ci)[0])
                    for comp in ("attn", "mlp"):
                        for ps in ("q", "post"):
                            off = len(P["don"]["q"]) - len(P["don"][ps])  # 'post' is a suffix of 'q'
                            for bn, Ls in bands.items():
                                patch = {(i, comp): (P[setting][ps], D[(i, comp)][off:]) for i in Ls}
                                sc.setdefault(f"{setting}|{comp}|{ps}|{bn}", []).append(run_lp(ids[setting], ci, patch=patch)[0])
            for k, s in sc.items():
                e = np.exp(np.array(s) - max(s)); e /= e.sum()
                row[k] = [float(v) for v in e]
            rows.append(row)
            log(f"[sc] {m} item {it + 1}/{cfg['n_items']} ({time.time() - t0:.0f}s)")
        dump(dict(model=m, L=L, bands=bands, rows=rows), path)
        del model
    log("[sc] done")


if __name__ == "__main__":
    main()
