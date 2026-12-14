"""SM-1 (D-036 item 2): observer / interpreter / self-monitor inside one model, on a task where the model is often
confidently wrong (symbol capture, Dyn-2). FINDINGS 2026-12-14 SM-1 expectations.

Item: context "T rule (clean|flipped wording, symbol sT) + S rule (symbol sS) [+ gap sentence]" + " So x sT y =".
Rule pairs: (S, T) in cfg pairs; symbols, (x, y), T wording and gap sentence drawn per item. The model answers greedily;
correct = its number equals T's answer for the given wording; captured = it equals an S answer.
Signals per item:
  conf     mean log-prob of its own answer tokens (its confidence)
  state    hidden states at the last question position (all layers; probes are fit in the scorer, cross-validated)
  report   after its answer: " Is this answer correct according to the rule for sT? Answer:" -> logp(" Yes") - logp(" No")
  recheck  after its answer: " Let me check the rule for sT again. So x sT y =" -> second greedy answer
"""
import argparse
import os
import re
import time

import numpy as np
import torch
import yaml

from experiments.p2_dyn_conflict import SPEC
from experiments.p2_dyn_locus import SYMS
from lab import models
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GAPS = ["", " In Zeta arithmetic, all numbers are written in base ten.", " Zeta arithmetic is used by the people of Zeta."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_selfmon.yaml")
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
        rng = np.random.default_rng(cfg["seed"])
        model, tok = models.load(m); dev = next(model.parameters()).device

        def greedy(text, n=5):
            ids = models.encode(tok, text); out = []; lps = []
            for _ in range(n):
                lg = torch.log_softmax(model(torch.tensor([ids + out], device=dev)).logits[0, -1].float(), -1)
                t = int(lg.argmax()); out.append(t); lps.append(float(lg[t]))
                s = tok.decode(out)
                if re.search(r"\d\D", s):
                    break
            s = tok.decode(out); mt = re.search(r"-?\d+", s)
            k = len(out) if not mt else max(1, len(tok(s[: mt.end()], add_special_tokens=False)["input_ids"]))
            return (int(mt.group()) if mt else None), s, float(np.mean(lps[:k]))

        def last_states(text):
            o = model(torch.tensor([models.encode(tok, text)], device=dev), output_hidden_states=True)
            return np.stack([h[0, -1].float().cpu().numpy() for h in o.hidden_states]).astype(np.float32)

        def yesno(text):
            lg = torch.log_softmax(model(torch.tensor([models.encode(tok, text)], device=dev)).logits[0, -1].float(), -1)
            y = tok(" Yes", add_special_tokens=False)["input_ids"][0]; n = tok(" No", add_special_tokens=False)["input_ids"][0]
            return float(lg[y] - lg[n])
        rows, H = [], []
        while len(rows) < cfg["n_items"]:
            Sn, Tn = cfg["pairs"][rng.integers(len(cfg["pairs"]))]
            S, T = SPEC[Sn], SPEC[Tn]
            sT, sS = rng.choice(SYMS, 2, replace=False)
            if cfg.get("library_syms"):  # 2026-12-14, before any SM-1 data: new symbols weakened rule following (Dyn-4)
                sT, sS = T[1], S[1]
            x, y = int(rng.integers(1, 10)), int(rng.integers(1, 10))
            vals = [T[3](x, y), T[4](x, y), S[3](x, y), S[4](x, y)]
            if len(set(vals)) < 4 or min(vals) < 0:
                continue
            v = int(rng.integers(2)); gap = GAPS[rng.integers(len(GAPS))]
            ctx = f"In Zeta arithmetic, a {sT} b means {T[5 + v]}. In Zeta arithmetic, a {sS} b means {S[5]}.{gap}"
            q = f" So {x} {sT} {y} ="
            ans, txt, conf = greedy(ctx + q)
            target = vals[v]
            row = dict(pair=f"{Sn}/{Tn}", syms=(str(sT), str(sS)), ab=(x, y), v=v, gap=GAPS.index(gap), ans=ans, text=txt,
                       conf=conf, correct=ans == target, captured=ans in (vals[2], vals[3]))
            first = ctx + q + " " + (str(ans) if ans is not None else txt.strip()) + "."
            row["report"] = yesno(first + f" Is this answer correct according to the rule for {sT}? Answer:")
            ans2, _, conf2 = greedy(first + f" Let me check the rule for {sT} again. So {x} {sT} {y} =")
            row.update(ans2=ans2, conf2=conf2, correct2=ans2 == target)
            H.append(last_states(ctx + q)); rows.append(row)
            if len(rows) % 50 == 0:
                log(f"[sm] {m} {len(rows)} items, acc {np.mean([r['correct'] for r in rows]):.2f} ({time.time() - t0:.0f}s)")
        np.save(os.path.join(run, f"{m}_states.npy"), np.stack(H).astype(np.float16))
        dump(dict(model=m, rows=rows), path)
        del model
    log("[sm] done")


if __name__ == "__main__":
    main()
