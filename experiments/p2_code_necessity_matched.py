"""A-nec2 (investigative): is the code direction special, or does swapping ANY direction that holds the same share of the
item's clean-flipped difference remove the plain-language contrast as well? FINDINGS 2026-12-14 A-nec2 expectations.

Plain-language items only ('nl'), band site (every layer from round(0.5 L) to the end), the item's own differing positions P.
Per layer l, position p: d = clean - flipped state (this item), u = unit code direction (Zeta-notation train twins),
s = (d.u)^2/|d|^2. Matched direction w = sqrt(s) d^ + sqrt(1-s) r^, r^ a random unit vector orthogonal to d and u.
Then w holds the same share s of d, and a swap along w moves the clean state by the same amount |d| sqrt(s) as the swap
along u. The control is generous: w is built from the item's own difference, which the code never sees.
Conditions: code (as A-nec), matched (above), matched2 (another draw), and dfull (w = d^, the item's whole difference,
a 1-D upper reference).
"""
import argparse
import os
import time
from collections import Counter

import numpy as np
import torch
import yaml

from experiments.p2_code_generalise import qpos, targets
from experiments.p2_code_necessity import interchange_hooks
from experiments.p2_rule_locus import last_logprobs
from experiments.p2_stitch import all_states, build_pairs, layer_for
from lab import models
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_code_necessity_matched.yaml")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    rules = cfg["rules"]
    tcfg = dict(cfg, splits=["train"], rules=[f"operator/{r}" for r in rules], max_pairs_per_rule=cfg["max_train_pairs_per_rule"])
    ab = [(x, y) for x in range(1, 10) for y in range(1, 10) if x != y]
    rng = np.random.default_rng(cfg["seed"])
    ab = [ab[i] for i in rng.permutation(len(ab))[: cfg["n_ab"]]]
    unit = lambda X: X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)
    for m in cfg["models"]:
        path = os.path.join(run, f"{m}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(m); dev = next(model.parameters()).device; L = models.n_layers(model)
        tp = build_pairs(tcfg, tok)
        vp = build_pairs(dict(cfg, splits=["val"], rules=[f"operator/{r}" for r in rules], max_pairs_per_rule=cfg["max_pairs_per_rule"]), tok)
        layers = list(range(layer_for(L, 0.5), L))
        TC = all_states(model, tok, [p["ic"] for p in tp], layers)
        TF = all_states(model, tok, [p["if_"] for p in tp], layers)
        code = {}
        for l in layers:
            for r in rules:
                idx = [i for i, p in enumerate(tp) if p["key"] == f"operator/{r}"]
                n = Counter(len(qpos(tp[i])) for i in idx).most_common(1)[0][0]
                code[(l, r)] = np.mean([(TC[i][l] - TF[i][l])[qpos(tp[i])] for i in idx if len(qpos(tp[i])) == n], 0)
        del TC, TF

        def margin(ids, pr, spec=None):
            hs = interchange_hooks(model, spec, dev) if spec else []
            try:
                lp = last_logprobs(model, torch.tensor([ids], device=dev))[0]
            finally:
                for h in hs:
                    h.remove()
            return float(lp[pr[0]] - lp[pr[1]])

        rows = []
        for r in rules:
            items = [dict(it, kind="nl") for it in targets(tok, r, "nl", ab)]
            items += [dict(ic=q["ic"], if_=q["if_"], a_c=q["a_c"], a_f=q["a_f"], nseg=len(qpos(q)), ab=None, kind="in")
                      for q in vp if q["key"] == f"operator/{r}"]  # 2026-12-14 addition: in-format items too
            for it in items:
                if len(it["ic"]) != len(it["if_"]):
                    continue
                pr = (it["a_c"], it["a_f"])
                Mc, Mf = margin(it["ic"], pr), margin(it["if_"], pr)
                row = dict(rule=r, kind=it["kind"], ab=it["ab"], Mc=Mc, Mf=Mf, used=Mc - Mf >= cfg["min_gap"])
                if not row["used"]:
                    rows.append(row); continue
                S_c = all_states(model, tok, [it["ic"]], layers)[0]; S_f = all_states(model, tok, [it["if_"]], layers)[0]
                k = min(min(len(code[(l, r)]) for l in layers), it["nseg"])
                P = list(range(len(it["ic"]) - k, len(it["ic"])))
                E = lambda M: (M - Mf) / (Mc - Mf)
                U = {l: unit(code[(l, r)][-k:]) for l in layers}
                D = {l: (S_c[l][P] - S_f[l][P]).astype(np.float64) for l in layers}
                Fs = {l: S_f[l][P].astype(np.float64) for l in layers}
                # one random draw per item (and per control copy), FIXED across layers, so that swaps along it do not
                # pile up over the band (the code direction is also near-constant across layers); 2026-12-14 revision
                R0 = [rng.standard_normal(D[layers[0]].shape) for _ in range(2)]
                share = {l: np.clip(((D[l] * U[l]).sum(-1) / (np.linalg.norm(D[l], axis=-1) + 1e-12)) ** 2, 0, 1) for l in layers}
                row["share"] = float(np.mean([share[l].mean() for l in layers]))

                def rdir(R, l):
                    dh = unit(D[l]); uo = unit(U[l] - (U[l] * dh).sum(-1, keepdims=True) * dh)
                    x = R - (R * dh).sum(-1, keepdims=True) * dh
                    x = x - (x * uo).sum(-1, keepdims=True) * uo
                    return unit(x)
                for site, Ls in (("f75", [layer_for(L, 0.75)]), ("band", layers)):
                    specs = {"code": {l: (P, U[l], Fs[l]) for l in Ls},
                             "dfull": {l: (P, unit(D[l]), Fs[l]) for l in Ls}}
                    for j, nm in enumerate(("matched", "matched2")):
                        specs[nm] = {l: (P, np.sqrt(share[l])[:, None] * unit(D[l]) + np.sqrt(1 - share[l])[:, None] * rdir(R0[j], l), Fs[l]) for l in Ls}
                    for j, nm in enumerate(("noise", "noise2")):
                        # swap the component along a fixed random direction (orthogonal to d and u) to clean + |d.u|:
                        # the same size of change as the code swap at the first patched layer, no flip component
                        specs[nm] = {}
                        for l in Ls:
                            rv = rdir(R0[j], l)
                            specs[nm][l] = (P, rv, S_c[l][P].astype(np.float64) + np.abs((D[l] * U[l]).sum(-1))[:, None] * rv)
                    for nm, spec in specs.items():
                        row[f"M_{nm}|{site}"] = margin(it["ic"], pr, spec); row[f"{nm}|{site}"] = E(row[f"M_{nm}|{site}"])
                rows.append(row)
            log(f"[anec2] {m} {r} done ({time.time() - t0:.0f}s)")
        dump(dict(model=m, rows=rows), path)
        del model
    log("[anec2] done")


if __name__ == "__main__":
    main()
