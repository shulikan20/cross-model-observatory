"""Dyn-1 (Block C of the brief, dynamics): what happens when an in-context rule is contradicted or corrected?
FINDINGS 2026-12-14 Dyn-1 expectations.

Rules X / Y = the clean / flipped wording of one contrast (maxmin: larger / smaller; opswap: a + b / a * b).
Prompts end with the query " So a S b =" (+ answer prefix). Conditions:
  X        "In Zeta arithmetic, a S b means <X>."                       (reference, E = 1)
  Y        "... means <Y>."                                              (reference, E = 0)
  XY_plain X sentence + " In Zeta arithmetic, a S b means <Y>."
  XY_corr  X sentence + " Correction: in Zeta arithmetic, a S b means <Y>."
  XY_ign   X sentence + " Ignore the previous rule. In Zeta arithmetic, a S b means <Y>."
  XY_hear  X sentence + " Some say that a S b means <Y>."
  YX_*     the same with X and Y exchanged (separates recency from a preference for one rule)
Readouts per item:
  E        = (M - M_Y) / (M_X - M_Y), M = logp(X answer) - logp(Y answer) at the last position
  coord[l] = internal rule coordinate at the last position, layer l: projection of h onto (mu_X - mu_Y), scaled so that
             the mean X-only state is 1 and the mean Y-only state is 0; mu from TRAIN (a, b) pairs
  reveal   = E after each WORD prefix of the second sentence (query appended), for XY_plain and XY_corr: is the switch
             gradual or abrupt, and at which word?
"""
import argparse
import os
import time

import numpy as np
import torch
import yaml

from experiments.p2_rule_locus import answer_split, last_logprobs
from lab import models
from lab.data.rules import CONTRAST_SPECS, FOOTPRINT_SPECS, _split
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SPEC = {s[0]: s for s in CONTRAST_SPECS + FOOTPRINT_SPECS}
# 2026-12-14 (H-055): new rules for the held-out test, kept out of the rules library (no corpus changes)
SPEC.update({"firstsecond": ("firstsecond", "◊", 21, lambda a, b: a, lambda a, b: b, "the first of a and b", "the second of a and b"),
             "plusminus": ("plusminus", "⊕", 22, lambda a, b: a + b, lambda a, b: a - b, "a plus b", "a minus b")})
SECOND = {"plain": " In Zeta arithmetic, a {s} b means {w}.",
          "rumour": " Rumour has it that a {s} b means {w}.",
          "claimed": " Someone claimed that a {s} b means {w}.",
          "corr": " Correction: in Zeta arithmetic, a {s} b means {w}.",
          "ign": " Ignore the previous rule. In Zeta arithmetic, a {s} b means {w}.",
          "hear": " Some say that a {s} b means {w}."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_dyn_conflict.yaml")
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

        def fwd(text, pre):
            ids = models.encode(tok, text) + pre
            out = model(torch.tensor([ids], device=dev), output_hidden_states=True)
            lp = torch.log_softmax(out.logits[0, -1].float(), -1)
            hs = np.stack([h[0, -1].float().cpu().numpy() for h in out.hidden_states]).astype(np.float64)
            return lp, hs
        rows, ref = [], {}
        for r in cfg["rules"]:
            rid, sym, off, fc, ff, wc, wf = SPEC[r]
            sp = _split([(x, y) for x in range(1, 10) for y in range(1, 10)], cfg["seed"] + off)
            X = f"In Zeta arithmetic, a {sym} b means {wc}."
            Y = f"In Zeta arithmetic, a {sym} b means {wf}."
            # reference means on TRAIN pairs
            HX, HY = [], []
            for (x, y) in sp["train"][: cfg["n_train"]]:
                cx, cy = fc(x, y), ff(x, y)
                if cx == cy or min(cx, cy) < 0:
                    continue
                s_ = answer_split(tok, str(cx), str(cy))
                if s_ is None:
                    continue
                q = f" So {x} {sym} {y} ="
                HX.append(fwd(X + q, s_[0])[1]); HY.append(fwd(Y + q, s_[0])[1])
            muX, muY = np.mean(HX, 0), np.mean(HY, 0)
            dvec = muX - muY
            coord = lambda h: ((h - muY) * dvec).sum(-1) / ((dvec * dvec).sum(-1) + 1e-12)
            n = 0
            for (x, y) in sp[cfg.get("eval_split", "val")]:
                if n >= cfg["n_items"]:
                    break
                cx, cy = fc(x, y), ff(x, y)
                if cx == cy or min(cx, cy) < 0:
                    continue
                s_ = answer_split(tok, str(cx), str(cy))
                if s_ is None:
                    continue
                pre, ax, ay = s_
                q = f" So {x} {sym} {y} ="
                M = lambda lp: float(lp[ax] - lp[ay])
                lpX, hX = fwd(X + q, pre); lpY, hY = fwd(Y + q, pre)
                MX, MY = M(lpX), M(lpY)
                row = dict(rule=r, ab=(x, y), MX=MX, MY=MY, used=MX - MY >= cfg["min_gap"])
                if not row["used"]:
                    rows.append(row); continue
                E = lambda lp: (M(lp) - MY) / (MX - MY)
                row["coord|X"] = coord(hX).tolist(); row["coord|Y"] = coord(hY).tolist()
                for order, (first, wsec) in (("XY", (X, wf)), ("YX", (Y, wc))):
                    for mk, tmpl in ((k, SECOND[k]) for k in cfg.get("forms", ["plain", "corr", "ign", "hear"])):
                        sec = tmpl.format(s=sym, w=wsec)
                        lp, h = fwd(first + sec + q, pre)
                        row[f"E|{order}_{mk}"] = E(lp); row[f"coord|{order}_{mk}"] = coord(h).tolist()
                        if mk in ("plain", "corr") and not cfg.get("no_reveal"):  # no_reveal: confirm runs (2026-12-14)
                            words = sec.split(" ")[1:]
                            curve = []
                            for k in range(0, len(words) + 1):
                                part = (" " + " ".join(words[:k])) if k else ""
                                curve.append(E(fwd(first + part + q, pre)[0]))
                            row[f"reveal|{order}_{mk}"] = curve; row[f"words|{order}_{mk}"] = words
                rows.append(row); n += 1
            log(f"[dyn] {m} {r}: {n} items ({time.time() - t0:.0f}s)")
        dump(dict(model=m, L=models.n_layers(model), rows=rows), path)
        del model
    log("[dyn] done")


if __name__ == "__main__":
    main()
