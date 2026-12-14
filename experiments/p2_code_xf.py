"""A-gen-xf (Block A): does model A's late rule-identity code, mapped into model B of ANOTHER family, switch B on
plain-language and new-notation versions of the rule? FINDINGS 2026-12-14 A-gen-xf expectations.

Per model m (f = 0.75): train-twin differences at the query positions (aligned from the end), and
code_m[r] = mean difference over rule r's train twins (most common query length), as in p2_code_generalise;
this is B's OWN code. The code SENT by A is the same mean over A's VAL twins (vcode), which no map fit sees:
a mean of the map's own training points maps onto B's training mean by construction (smoke: cos 0.99999).
Per ordered pair (A, B), A != B: difference maps fit on train twins matched by item (same query length in both):
  D_in   fit on all fit rules (including r)            D_out_r  fit with rule r left out
Conditions on B's flipped targets (last k positions, aligned from the end), alpha in {1, 2}:
  own        B's own code (within-model ceiling, = A-gen)
  map_in     D_in(code_A[r])
  map_out    D_out_r(code_A[r])
  other_in   D_in(code_A[r']) for another rule r', rescaled to |map_in| (specificity)
  rand       random directions with map_in's per-position norms

    python3 -m experiments.p2_code_xf --config configs/p2_code_xf.yaml
"""
import argparse
import os
import time
from collections import Counter

import numpy as np
import torch
import yaml

from experiments.m1_forms import free_cache
from experiments.p2_code_generalise import targets
from experiments.p2_late_diag import fit_lin0
from experiments.p2_rule_locus import last_logprobs, replace_states
from experiments.p2_stitch import all_states, build_pairs, layer_for
from lab import models
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
qpos = lambda p: list(range(len(p["ic"]) - len(p["after"]) + len(p["rest"]), len(p["ic"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_code_xf.yaml")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    rules, ms, f = cfg["rules"], cfg["models"], cfg["frac"]
    tcfg = dict(cfg, splits=["train"], rules=cfg["fit_rules"], max_pairs_per_rule=cfg["max_train_pairs_per_rule"])
    vcfg = dict(cfg, splits=["val"], rules=[f"operator/{r}" for r in cfg["rules"]], max_pairs_per_rule=cfg["max_train_pairs_per_rule"])
    ab = [(x, y) for x in range(1, 10) for y in range(1, 10) if x != y]
    perm = np.random.default_rng(cfg["seed"]).permutation(len(ab))
    ab = [ab[i] for i in perm[: cfg["n_ab"]]]  # the explore (a, b) pairs of A-gen
    DIF, KEY, CODE, VCODE, TGT = {}, {}, {}, {}, {}
    for m in ms:
        t0 = time.time()
        model, tok = models.load(m); l = layer_for(models.n_layers(model), f)
        tp = {p["item"]: p for p in build_pairs(tcfg, tok)}
        items = list(tp)
        C = all_states(model, tok, [tp[i]["ic"] for i in items], [l]); F = all_states(model, tok, [tp[i]["if_"] for i in items], [l])
        DIF[m] = {i: (C[j][l] - F[j][l])[qpos(tp[i])].astype(np.float64) for j, i in enumerate(items)}
        KEY[m] = {i: tp[i]["key"] for i in items}
        CODE[m] = {}
        for r in rules:
            its = [i for i in items if KEY[m][i] == f"operator/{r}"]
            n = Counter(len(DIF[m][i]) for i in its).most_common(1)[0][0]
            CODE[m][r] = np.mean([DIF[m][i] for i in its if len(DIF[m][i]) == n], 0)
        vp = build_pairs(vcfg, tok)
        VC = all_states(model, tok, [p["ic"] for p in vp], [l]); VF = all_states(model, tok, [p["if_"] for p in vp], [l])
        VCODE[m] = {}
        for r in rules:
            ds = [(VC[j][l] - VF[j][l])[qpos(p)].astype(np.float64) for j, p in enumerate(vp) if p["key"] == f"operator/{r}"]
            n = Counter(len(d) for d in ds).most_common(1)[0][0]
            VCODE[m][r] = np.mean([d for d in ds if len(d) == n], 0)
        TGT[m] = {r: {kind: targets(tok, r, kind, ab) for kind in cfg["kinds"]} for r in rules}
        log(f"[cxf] {m}: {len(items)} train twins, layer {l} ({time.time() - t0:.0f}s)")
        del model; free_cache()
    rng = np.random.default_rng(cfg["seed"])
    for B in ms:
        path = os.path.join(run, f"B_{B}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(B); dev = next(model.parameters()).device; lb = layer_for(models.n_layers(model), f)

        def margin(ids, pr, P=None, vecs=None):
            x = torch.tensor([ids], device=dev)
            if P is None:
                lp = last_logprobs(model, x)[0]
            else:
                T = len(ids); mask = torch.zeros(1, T, dtype=torch.bool); mask[0, P] = True
                new = torch.zeros(1, T, vecs.shape[1]); new[0, P] = torch.tensor(vecs, dtype=torch.float32)
                with replace_states(model, lb, mask.to(dev), new.to(dev)):
                    lp = last_logprobs(model, x)[0]
            return float(lp[pr[0]] - lp[pr[1]])
        # flipped-target baselines once per B
        base = {}
        for r in rules:
            for kind, its in TGT[B][r].items():
                for j, it in enumerate(its):
                    pr = (it["a_c"], it["a_f"]); Mc, Mf = margin(it["ic"], pr), margin(it["if_"], pr)
                    if Mc - Mf >= cfg["min_gap"]:
                        base[(r, kind, j)] = (Mc, Mf, all_states(model, tok, [it["if_"]], [lb])[0][lb].astype(np.float64))
        rows = []
        for A in ms:
            if A == B:
                continue
            shared = [i for i in DIF[B] if i in DIF[A] and len(DIF[A][i]) == len(DIF[B][i])]
            fit = lambda keep: fit_lin0(np.concatenate([DIF[A][i] for i in keep]), np.concatenate([DIF[B][i] for i in keep]), cfg["ridge"])
            Din = fit(shared)
            for r in rules:
                Dout = fit([i for i in shared if KEY[B][i] != f"operator/{r}"])
                cands = {"own": CODE[B][r], "map_in": Din(VCODE[A][r]), "map_out": Dout(VCODE[A][r])}
                ro = [q for q in rules if q != r][int(rng.integers(len(rules) - 1))]
                for kind, its in TGT[B][r].items():
                    for j, it in enumerate(its):
                        if (r, kind, j) not in base:
                            continue
                        Mc, Mf, S = base[(r, kind, j)]
                        pr = (it["a_c"], it["a_f"])
                        row = dict(A=A, B=B, rule=r, kind=kind, ab=it["ab"], other=ro)
                        def put(nm, v):
                            k = min(len(v), it["nseg"]); P = list(range(len(it["if_"]) - k, len(it["if_"])))
                            for al in cfg["alphas"]:
                                row[f"{nm}|{al:g}"] = (margin(it["if_"], pr, P, S[P] + al * v[-k:]) - Mf) / (Mc - Mf)
                            return k
                        for nm, v in cands.items():
                            put(nm, v)
                        mi = cands["map_in"]
                        o = Din(VCODE[A][ro]); n = min(len(o), len(mi))
                        ov = np.zeros_like(mi); ov[-n:] = o[-n:]; ov *= np.linalg.norm(mi) / (np.linalg.norm(ov) + 1e-12)
                        put("other_in", ov)
                        u = rng.standard_normal(mi.shape); u = u / np.linalg.norm(u, axis=1, keepdims=True) * np.linalg.norm(mi, axis=1, keepdims=True)
                        put("rand", u)
                        row["cos_in_own"] = float((mi[-1] @ CODE[B][r][-1]) / (np.linalg.norm(mi[-1]) * np.linalg.norm(CODE[B][r][-1]) + 1e-12))
                        rows.append(row)
            log(f"[cxf] B={B} A={A} done ({time.time() - t0:.0f}s)")
        dump(dict(B=B, rows=rows), path)
        del model; free_cache()
    log("[cxf] done")


if __name__ == "__main__":
    main()
