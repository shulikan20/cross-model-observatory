"""A-persist (Block A x C3): does an injected rule code persist to a LATER, unpatched query in the same context?
FINDINGS 2026-12-14 A-persist expectations.

Within each model; code_R = mean late (f) query-position difference over train twins (as p2_code_generalise).
Prompt under the FLIPPED rule text with two queries:
    <flipped rule text> So a1 ? b1 = <ans1>. So a2 ? b2 =
ans1 is written either as the flipped rule's answer ("text-consistent") or as the clean rule's answer
("code-consistent", i.e. visible evidence for the clean rule). Read Q2: M = logp(clean ans2) - logp(flipped ans2),
    E = (M - M_flipprompt) / (M_cleanprompt - M_flipprompt),
where the reference prompts are the same two-query prompts under the flipped / clean rule text with ans1 written
per that prompt's own rule (the model's ordinary behaviour).
Conditions (alpha in {1, 2}): none; patch_q1 (code added at Q1's query positions only, Q2 untouched);
patch_q2 (code at Q2, the local effect, positive control); rand_q1 (random directions with the code's norms at Q1).
"""
import argparse
import os
import time
from collections import Counter

import numpy as np
import torch
import yaml

from experiments.p2_rule_locus import answer_split, last_logprobs
from experiments.p2_stitch import all_states, build_pairs, layer_for
from lab import models
from lab.data.rules import CONTRAST_SPECS, FOOTPRINT_SPECS
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
qpos = lambda p: list(range(len(p["ic"]) - len(p["after"]) + len(p["rest"]), len(p["ic"])))
SPEC = {s[0]: s for s in CONTRAST_SPECS + FOOTPRINT_SPECS}


def add_hook(model, layer, P, vec, dev):
    mod = models.hook_module(model, layer)
    v = torch.tensor(vec, dtype=torch.float32, device=dev)

    def hook(module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        hs = hs.clone(); hs[0, P] = hs[0, P] + v.to(hs.dtype)
        return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs
    return mod.register_forward_hook(hook)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_code_persist.yaml")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    rules, f = cfg["rules"], cfg["frac"]
    tcfg = dict(cfg, splits=["train"], rules=[f"operator/{r}" for r in rules], max_pairs_per_rule=cfg["max_train_pairs_per_rule"])
    rng = np.random.default_rng(cfg["seed"])
    ab = [(x, y) for x in range(1, 10) for y in range(1, 10) if x != y]
    for m in cfg["models"]:
        path = os.path.join(run, f"{m}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(m); dev = next(model.parameters()).device; l = layer_for(models.n_layers(model), f)
        tp = build_pairs(tcfg, tok)
        C = all_states(model, tok, [p["ic"] for p in tp], [l]); F = all_states(model, tok, [p["if_"] for p in tp], [l])
        code = {}
        for r in rules:
            idx = [i for i, p in enumerate(tp) if p["key"] == f"operator/{r}"]
            n = Counter(len(qpos(tp[i])) for i in idx).most_common(1)[0][0]
            code[r] = np.mean([(C[i][l] - F[i][l])[qpos(tp[i])] for i in idx if len(qpos(tp[i])) == n], 0).astype(np.float64)

        def margin(ids, pr, hooks=()):
            hs = [add_hook(model, l, P, v, dev) for P, v in hooks]
            try:
                lp = last_logprobs(model, torch.tensor([ids], device=dev))[0]
            finally:
                for h in hs:
                    h.remove()
            return float(lp[pr[0]] - lp[pr[1]])
        rows = []
        for r in rules:
            rid, sym, off, fc, ff, wc, wf = SPEC[r]
            order = rng.permutation(len(ab))
            k = 0
            for j in range(0, len(order) - 1, 2):
                if k >= cfg["n_items"]:
                    break
                (a1, b1), (a2, b2) = ab[order[j]], ab[order[j + 1]]
                c1, f1, c2, f2 = fc(a1, b1), ff(a1, b1), fc(a2, b2), ff(a2, b2)
                if c1 == f1 or c2 == f2 or min(c1, f1, c2, f2) < 0:
                    continue
                sp = answer_split(tok, str(c2), str(f2))
                if sp is None:
                    continue
                pre, ac, af = sp
                rc, rf = f"In Zeta arithmetic, a {sym} b means {wc}.", f"In Zeta arithmetic, a {sym} b means {wf}."
                q1, q2 = f" So {a1} {sym} {b1} =", f" So {a2} {sym} {b2} ="

                def build(rule_text, ans1):
                    head = models.encode(tok, rule_text)
                    s1 = models.encode(tok, rule_text + q1)
                    s2 = models.encode(tok, rule_text + q1 + f" {ans1}." + q2) + pre
                    if s1[:len(head)] != head or s2[:len(s1)] != s1:
                        return None
                    return s2, list(range(len(head), len(s1)))
                ref_c, ref_f = build(rc, c1), build(rf, f1)
                txt, cod = build(rf, f1), build(rf, c1)
                if None in (ref_c, ref_f, txt, cod):
                    continue
                pr = (ac, af)
                Mc, Mf = margin(ref_c[0], pr), margin(ref_f[0], pr)
                row = dict(rule=r, ab1=(a1, b1), ab2=(a2, b2), Mc=Mc, Mf=Mf, used=Mc - Mf >= cfg["min_gap"])
                if not row["used"]:
                    rows.append(row); continue
                for ctx, (ids, Q1) in (("text", txt), ("code", cod)):
                    # Q2 query positions: from the end, as many as the query segment " So a2 ? b2 =" + answer prefix
                    nq2 = len(models.encode(tok, q2)) + len(pre)
                    Q2 = list(range(len(ids) - nq2, len(ids)))
                    E = lambda M: (M - Mf) / (Mc - Mf)
                    row[f"{ctx}|none"] = E(margin(ids, pr))
                    for al in cfg["alphas"]:
                        kq1 = min(len(code[r]), len(Q1)); kq2 = min(len(code[r]), len(Q2))
                        v1 = al * code[r][-kq1:]; v2 = al * code[r][-kq2:]
                        u = rng.standard_normal(v1.shape); u = u / np.linalg.norm(u, axis=1, keepdims=True) * np.linalg.norm(v1, axis=1, keepdims=True)
                        row[f"{ctx}|patch_q1|{al:g}"] = E(margin(ids, pr, [(Q1[-kq1:], v1)]))
                        row[f"{ctx}|patch_q2|{al:g}"] = E(margin(ids, pr, [(Q2[-kq2:], v2)]))
                        row[f"{ctx}|rand_q1|{al:g}"] = E(margin(ids, pr, [(Q1[-kq1:], u)]))
                rows.append(row); k += 1
            log(f"[persist] {m} {r}: {k} items ({time.time() - t0:.0f}s)")
        dump(dict(model=m, rows=rows), path)
        del model
    log("[persist] done")


if __name__ == "__main__":
    main()
