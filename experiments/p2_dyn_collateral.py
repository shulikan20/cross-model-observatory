"""Dyn-2 (brief's Block C): does contradicting one in-context rule disturb an unrelated rule held in the same context?
FINDINGS 2026-12-14 Dyn-2 expectations.

Context = T rule (bystander, clean wording) + S rule (target, clean wording X) + an addition:
  none     nothing
  neutral  a third, unrelated rule with its own symbol                   (length control: any added rule sentence)
  repeat   S restated with the same wording X
  plain    S contradicted: " In Zeta arithmetic, a S b means <Y>."
  corr     " Correction: in Zeta arithmetic, a S b means <Y>."
  ign      " Ignore the previous rule. In Zeta arithmetic, a S b means <Y>."
Queries " So x S y =" (target) and " So x T y =" (bystander).
  E_T(cond) = (M - M_Tflip) / (M_Tclean - M_Tflip), references = context "T clean + S X" vs "T flipped + S X", no addition
  E_S(cond) likewise with S clean / S flipped references.
  coordT[l] = projection of the last-position state on the T clean - T flipped mean difference (train pairs), scaled to
              reference 1 / 0.
"""
import argparse
import os
import time

import numpy as np
import torch
import yaml

from experiments.p2_dyn_conflict import SPEC
from experiments.p2_rule_locus import answer_split
from lab import models
from lab.data.rules import _split
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ADD = {"none": "", "neutral": " In Zeta arithmetic, a {ns} b means {nw}.", "repeat": " In Zeta arithmetic, a {s} b means {x}.",
       "plain": " In Zeta arithmetic, a {s} b means {y}.", "corr": " Correction: in Zeta arithmetic, a {s} b means {y}.",
       "ign": " Ignore the previous rule. In Zeta arithmetic, a {s} b means {y}."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_dyn_collateral.yaml")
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
            out = model(torch.tensor([models.encode(tok, text) + pre], device=dev), output_hidden_states=True)
            lp = torch.log_softmax(out.logits[0, -1].float(), -1)
            return lp, np.stack([h[0, -1].float().cpu().numpy() for h in out.hidden_states]).astype(np.float64)
        rows = []
        for (s_rule, t_rule, n_rule) in cfg["triples"]:
            S, T, N = SPEC[s_rule], SPEC[t_rule], SPEC[n_rule]
            sent = lambda sp, w: f"In Zeta arithmetic, a {sp[1]} b means {w}."
            SX, SY = sent(S, S[5]), sent(S, S[6]); TX, TY = sent(T, T[5]), sent(T, T[6])
            adds = {k: v.format(s=S[1], x=S[5], y=S[6], ns=N[1], nw=N[5]) for k, v in ADD.items()}
            for role, Q in (("T", T), ("S", S)):
                sp = _split([(x, y) for x in range(1, 10) for y in range(1, 10)], cfg["seed"] + Q[2])
                ref_c, ref_f = (TX + " " + SX, TY + " " + SX) if role == "T" else (TX + " " + SX, TX + " " + SY)

                def items(split, k):
                    out = []
                    for (x, y) in sp[split]:
                        cx, cy = Q[3](x, y), Q[4](x, y)
                        if cx == cy or min(cx, cy) < 0:
                            continue
                        s_ = answer_split(tok, str(cx), str(cy))
                        if s_ is not None:
                            out.append(((x, y), s_))
                        if len(out) >= k:
                            break
                    return out
                Hc, Hf = [], []
                for (x, y), s_ in items("train", cfg["n_train"]):
                    q = f" So {x} {Q[1]} {y} ="
                    Hc.append(fwd(ref_c + q, s_[0])[1]); Hf.append(fwd(ref_f + q, s_[0])[1])
                muC, muF = np.mean(Hc, 0), np.mean(Hf, 0); dv = muC - muF
                coord = lambda h: (((h - muF) * dv).sum(-1) / ((dv * dv).sum(-1) + 1e-12)).tolist()
                for (x, y), (pre, ac, af) in items(cfg.get("eval_split", "val"), cfg["n_items"]):
                    q = f" So {x} {Q[1]} {y} ="
                    M = lambda lp: float(lp[ac] - lp[af])
                    Mc, Mf = M(fwd(ref_c + q, pre)[0]), M(fwd(ref_f + q, pre)[0])
                    row = dict(triple=f"{s_rule}/{t_rule}/{n_rule}", role=role, ab=(x, y), Mc=Mc, Mf=Mf, used=Mc - Mf >= cfg["min_gap"])
                    if row["used"]:
                        for k, ad in adds.items():
                            lp, h = fwd(TX + " " + SX + ad + q, pre)
                            row[f"E|{k}"] = (M(lp) - Mf) / (Mc - Mf); row[f"coord|{k}"] = coord(h)
                    rows.append(row)
            log(f"[dyn2] {m} {s_rule}/{t_rule}/{n_rule} ({time.time() - t0:.0f}s)")
        dump(dict(model=m, L=models.n_layers(model), rows=rows), path)
        del model
    log("[dyn2] done")


if __name__ == "__main__":
    main()
