"""Dyn-3: when a question about symbol T is captured by the adjacent rule S, is T's rule still represented (observer) and
can the model still state it (report)? FINDINGS 2026-12-14 Dyn-3 expectations (H-058).

Context "T rule (clean | flipped wording) + S rule (X)" then:
  apply   " So x T y ="                      -> application (capture measured as in Dyn-2 v2)
  floorq  " So x S y ="                      -> question about S: T's wording is present but irrelevant (decoding floor)
  report  " In other words, a T b means"     -> full-string log-prob of T's clean wording, T's flipped wording, S's X, S's Y
Also "Tonly" contexts (T rule alone) for apply.
Observer: per layer, last-position state; direction = mean(clean) - mean(flipped) over TRAIN (x, y); accuracy on VAL
items of sign((h - midpoint) . direction), for apply / floorq / Tonly. Report items are per wording, no (x, y).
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_dyn_select.yaml")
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

        def states(text):
            out = model(torch.tensor([models.encode(tok, text)], device=dev), output_hidden_states=True)
            return np.stack([h[0, -1].float().cpu().numpy() for h in out.hidden_states]).astype(np.float64)

        def seqlp(prompt, conts):
            p = models.encode(tok, prompt); out = []
            for c in conts:
                ci = tok(c, add_special_tokens=False)["input_ids"]
                lp = torch.log_softmax(model(torch.tensor([p + ci], device=dev)).logits[0, len(p) - 1:-1].float(), -1)
                out.append(float(sum(lp[i, t] for i, t in enumerate(ci))))
            return out
        res = {}
        for (s_rule, t_rule) in cfg["pairs"]:
            S, T = SPEC[s_rule], SPEC[t_rule]
            sent = lambda sp, w: f"In Zeta arithmetic, a {sp[1]} b means {w}."
            ctx = {"c": sent(T, T[5]) + " " + sent(S, S[5]), "f": sent(T, T[6]) + " " + sent(S, S[5])}
            only = {"c": sent(T, T[5]), "f": sent(T, T[6])}
            key = f"{s_rule}/{t_rule}"
            # report: restating T's rule after the two-rule context
            conts = [" " + T[5] + ".", " " + T[6] + ".", " " + S[5] + ".", " " + S[6] + "."]
            res[key] = dict(report={v: seqlp(ctx[v] + f" In other words, a {T[1]} b means", conts) for v in "cf"},
                            report_only={v: seqlp(only[v] + f" In other words, a {T[1]} b means", conts) for v in "cf"})
            spT = _split([(x, y) for x in range(1, 10) for y in range(1, 10)], cfg["seed"] + T[2])
            spS = _split([(x, y) for x in range(1, 10) for y in range(1, 10)], cfg["seed"] + S[2])
            H = {}
            for cond, sp, sym, base in (("apply", spT, T[1], ctx), ("floorq", spS, S[1], ctx), ("Tonly", spT, T[1], only)):
                for split, k in (("train", cfg["n_train"]), (cfg.get("eval_split", "val"), cfg["n_items"])):
                    for v in "cf":
                        H[(cond, split, v)] = np.stack([states(base[v] + f" So {x} {sym} {y} =") for (x, y) in sp[split][:k]])
            acc = {}
            ev = cfg.get("eval_split", "val")
            for cond in ("apply", "floorq", "Tonly"):
                mc, mf = H[(cond, "train", "c")].mean(0), H[(cond, "train", "f")].mean(0)
                d, mid = mc - mf, (mc + mf) / 2
                pc = ((H[(cond, ev, "c")] - mid) * d).sum(-1) > 0
                pf = ((H[(cond, ev, "f")] - mid) * d).sum(-1) < 0
                acc[cond] = np.concatenate([pc, pf], 0).mean(0).tolist()
            for src, dst in (("Tonly", "apply"), ("apply", "Tonly"), ("Tonly", "floorq")):
                mc, mf = H[(src, "train", "c")].mean(0), H[(src, "train", "f")].mean(0)
                d = mc - mf; mid2 = (H[(dst, "train", "c")].mean(0) + H[(dst, "train", "f")].mean(0)) / 2
                pc = ((H[(dst, ev, "c")] - mid2) * d).sum(-1) > 0; pf = ((H[(dst, ev, "f")] - mid2) * d).sum(-1) < 0
                acc[f"{src}->{dst}"] = np.concatenate([pc, pf], 0).mean(0).tolist()
            res[key]["acc"] = acc; res[key]["n_eval"] = 2 * cfg["n_items"]
            log(f"[sel] {m} {key} ({time.time() - t0:.0f}s)")
        dump(dict(model=m, L=models.n_layers(model), res=res), path)
        del model
    log("[sel] done")


if __name__ == "__main__":
    main()
