"""A-swap (Block A, computational transfer within a model): does the code of one ARGUMENT-SWAP rule swap the arguments
of a DIFFERENT rule's formula? FINDINGS 2026-12-14 A-swap expectations.

Swap family (clean f(a, b), flipped f(b, a)): ordswap (2a+b | a+2b), sqswap (a*a+b | a+b*b), tens (10a+b | 10b+a),
abab (a*b+a | a*b+b). Non-swap sources: opswap (+ | *), pk5 (+5 | -5), off10 (+10 | +20), maxmin (max | min).
Codes: mean late (f) query-position clean - flipped difference over train twins, per position aligned from the end.
Target T (swap family), its flipped val twin; add alpha * (source code, scaled to T's own code norm) at T's query
positions; readout E = (M - M_flip) / (M_clean - M_flip) on T's clean vs flipped answers.
Conditions: own (T's own code), each other swap source, each non-swap source, rand (random rows, T's code norms).
"""
import argparse
import os
import time
from collections import Counter

import numpy as np
import torch
import yaml

from experiments.p2_code_generalise import qpos
from experiments.p2_rule_locus import last_logprobs, replace_states
from experiments.p2_stitch import all_states, build_pairs, layer_for
from lab import models
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SWAP = ["ordswap", "sqswap", "tens", "abab"]
NONSWAP = ["opswap", "pk5", "off10", "maxmin"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_code_roleswap.yaml")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    allr = cfg.get("sources", SWAP + NONSWAP)  # 2026-12-14: configurable for A-edit
    tcfg = dict(cfg, splits=["train"], rules=[f"operator/{r}" for r in allr], max_pairs_per_rule=cfg["max_train_pairs_per_rule"])
    vcfg = dict(cfg, splits=[cfg.get("eval_split", "val")], rules=[f"operator/{r}" for r in cfg.get("targets", SWAP)],
                max_pairs_per_rule=cfg["max_pairs_per_rule"])
    rng = np.random.default_rng(cfg["seed"])
    for m in cfg["models"]:
        path = os.path.join(run, f"{m}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(m); dev = next(model.parameters()).device; L = models.n_layers(model)
        tp, vp = build_pairs(tcfg, tok), build_pairs(vcfg, tok)
        lays = {f: layer_for(L, f) for f in cfg["fracs"]}
        TC = all_states(model, tok, [p["ic"] for p in tp], sorted(set(lays.values())))
        TF = all_states(model, tok, [p["if_"] for p in tp], sorted(set(lays.values())))
        code, ntrain = {}, {}
        for f, l in lays.items():
            for r in allr:
                idx = [i for i, p in enumerate(tp) if p["key"] == f"operator/{r}"]
                ntrain[r] = len(idx)
                if not idx:
                    continue
                n = Counter(len(qpos(tp[i])) for i in idx).most_common(1)[0][0]
                code[(f, r)] = np.mean([(TC[i][l] - TF[i][l])[qpos(tp[i])] for i in idx if len(qpos(tp[i])) == n], 0).astype(np.float64)
        del TC, TF
        geo = {}
        for f in lays:
            for s in allr:
                for t in allr:
                    if (f, s) in code and (f, t) in code:
                        k = min(len(code[(f, s)]), len(code[(f, t)]))
                        x, y = code[(f, s)][-k:].ravel(), code[(f, t)][-k:].ravel()
                        geo[f"{f}|{s}|{t}"] = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))

        def margin(ids, pr, layer=None, P=None, vecs=None):
            x = torch.tensor([ids], device=dev)
            if layer is None:
                lp = last_logprobs(model, x)[0]
            else:
                Tn = len(ids); mask = torch.zeros(1, Tn, dtype=torch.bool); mask[0, P] = True
                new = torch.zeros(1, Tn, vecs.shape[1]); new[0, P] = torch.tensor(vecs, dtype=torch.float32)
                with replace_states(model, layer, mask.to(dev), new.to(dev)):
                    lp = last_logprobs(model, x)[0]
            return float(lp[pr[0]] - lp[pr[1]])
        rows = []
        for p in vp:
            T = p["key"].split("/")[1]
            pr = (p["a_c"], p["a_f"])
            Mc, Mf = margin(p["ic"], pr), margin(p["if_"], pr)
            row = dict(target=T, Mc=Mc, Mf=Mf, used=Mc - Mf >= cfg["min_gap"], item=p.get("item"))
            if not row["used"]:
                rows.append(row); continue
            base_states = all_states(model, tok, [p["if_"]], sorted(set(lays.values())))[0]
            nseg = len(qpos(p))
            for f, l in lays.items():
                own = code[(f, T)]
                k = min(len(own), nseg)
                P = list(range(len(p["if_"]) - k, len(p["if_"])))
                base = base_states[l][P].astype(np.float64)
                tn = np.linalg.norm(own[-k:])
                vecs = {}
                for s in allr:
                    if (f, s) not in code:
                        continue
                    v = code[(f, s)][-min(len(code[(f, s)]), k):]
                    if len(v) < k:
                        v = np.vstack([np.zeros((k - len(v), v.shape[1])), v])
                    vecs["own" if s == T else s] = v * (tn / (np.linalg.norm(v) + 1e-12))
                for sname, bname in cfg.get("derived", []):  # 2026-12-14 (H-069 test): split s's code into its part along b and the rest
                    if sname in vecs or (sname == T and "own" in vecs):
                        vs = vecs["own" if sname == T else sname]
                        vb = vecs.get("own" if bname == T else bname)
                        if vb is None:
                            continue
                        par = (np.sum(vs * vb, 1, keepdims=True) / (np.sum(vb * vb, 1, keepdims=True) + 1e-12)) * vb
                        vecs[f"{sname}_par_{bname}"], vecs[f"{sname}_perp_{bname}"] = par, vs - par
                u = rng.standard_normal(own[-k:].shape)
                vecs["rand"] = u / np.linalg.norm(u, axis=1, keepdims=True) * np.linalg.norm(own[-k:], axis=1, keepdims=True)
                for nm, v in vecs.items():
                    for al in cfg["alphas"]:
                        row[f"{nm}|{f}|{al:g}"] = (margin(p["if_"], pr, l, P, base + al * v) - Mf) / (Mc - Mf)
            rows.append(row)
        log(f"[aswap] {m} done ({time.time() - t0:.0f}s); train twins {ntrain}")
        dump(dict(model=m, rows=rows, geo=geo, ntrain=ntrain), path)
        del model
    log("[aswap] done")


if __name__ == "__main__":
    main()
