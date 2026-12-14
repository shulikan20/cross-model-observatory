"""A-nec (Block A/D): is the rule-identity code direction NECESSARY, not only sufficient?
FINDINGS 2026-12-14 A-nec expectations.

Within each model. code_R = mean late query-position difference (clean - flipped) over train twins, per position aligned
from the end (as p2_code_generalise). Directional interchange on the CLEAN prompt at query positions P:
    h_p <- h_p + ((f_p - h_p) . u_p) u_p
with f_p the same item's flipped-prompt state at that layer and position, and u_p a unit direction. Only the component along
u_p is swapped to the flipped value; the rest of the state is untouched. Readout on the clean prompt:
    E = (M - M_flip) / (M_clean - M_flip)   (1 = rule kept, 0 = fully flipped).
Directions: code (u_p = code_R[p]/|.|), other (another rule's code), rand (random unit), and the full interchange
(all dimensions at P = replace by flipped states; reference for how much P at that layer carries at all), plus sham
(hook installed, f_p := h_p, i.e. zero change).
Sites: single layer at each frac; 'band' = every layer from round(0.5 L) to L-1 (code direction re-estimated per layer).
Targets: 'in' (same-format val twins) and 'nl' (plain-language contrast, no invented operator).
"""
import argparse
import os
import time
from collections import Counter

import numpy as np
import torch
import yaml

from experiments.p2_code_generalise import qpos, targets
from experiments.p2_rule_locus import last_logprobs
from experiments.p2_stitch import all_states, build_pairs, layer_for
from lab import models
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def interchange_hooks(model, spec, dev):
    """spec: {layer: (P, U [k,d] unit rows or None for full, Fst [k,d] target states)}."""
    hs = []
    for layer, (P, U, Fst) in spec.items():
        mod = models.hook_module(model, layer)
        f = torch.tensor(Fst, dtype=torch.float32, device=dev)
        u = None if U is None else torch.tensor(U, dtype=torch.float32, device=dev)

        def hook(module, inputs, output, P=P, u=u, f=f):
            hs_ = output[0] if isinstance(output, tuple) else output
            hs_ = hs_.clone(); h = hs_[0, P].float()
            if u is None:
                new = f
            else:
                new = h + ((f - h) * u).sum(-1, keepdim=True) * u
            hs_[0, P] = new.to(hs_.dtype)
            return (hs_,) + tuple(output[1:]) if isinstance(output, tuple) else hs_
        hs.append(mod.register_forward_hook(hook))
    return hs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_code_necessity.yaml")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    rules = cfg["rules"]
    tcfg = dict(cfg, splits=["train"], rules=[f"operator/{r}" for r in rules], max_pairs_per_rule=cfg["max_train_pairs_per_rule"])
    vcfg = dict(cfg, splits=["val"], rules=[f"operator/{r}" for r in rules], max_pairs_per_rule=cfg["max_pairs_per_rule"])
    ab = [(x, y) for x in range(1, 10) for y in range(1, 10) if x != y]
    rng = np.random.default_rng(cfg["seed"])
    perm = rng.permutation(len(ab))
    if cfg.get("heldout_ab"):  # H-049 confirm: the (a, b) pairs NOT used by the explore run (same seed's first n_ab)
        ab = [ab[i] for i in perm[cfg["n_ab"]: 2 * cfg["n_ab"]]]
    else:
        ab = [ab[i] for i in perm[: cfg["n_ab"]]]
    for m in cfg["models"]:
        path = os.path.join(run, f"{m}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(m); dev = next(model.parameters()).device; L = models.n_layers(model)
        tp, vp = build_pairs(tcfg, tok), build_pairs(vcfg, tok)
        single = {f"{f:g}": [layer_for(L, f)] for f in cfg["fracs"]}
        sites = dict(single, band=list(range(layer_for(L, 0.5), L)))
        alll = sorted({l for v in sites.values() for l in v})
        TC = all_states(model, tok, [p["ic"] for p in tp], alll)
        TF = all_states(model, tok, [p["if_"] for p in tp], alll)
        code = {}
        for l in alll:
            for r in rules:
                idx = [i for i, p in enumerate(tp) if p["key"] == f"operator/{r}"]
                n = Counter(len(qpos(tp[i])) for i in idx).most_common(1)[0][0]
                code[(l, r)] = np.mean([(TC[i][l] - TF[i][l])[qpos(tp[i])] for i in idx if len(qpos(tp[i])) == n], 0)
        del TC, TF
        T = {r: dict(**{"in": [dict(ic=p["ic"], if_=p["if_"], a_c=p["a_c"], a_f=p["a_f"], nseg=len(qpos(p)), ab=None)
                                for p in vp if p["key"] == f"operator/{r}"]},
                     **{k: targets(tok, r, k, ab) for k in cfg["kinds"] if k != "in"}) for r in rules}
        unit = lambda X: X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)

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
            others = [q for q in rules if q != r]
            for kind, items in T[r].items():
                for it in items:
                    pr = (it["a_c"], it["a_f"])
                    Mc, Mf = margin(it["ic"], pr), margin(it["if_"], pr)
                    row = dict(rule=r, kind=kind, ab=it["ab"], Mc=Mc, Mf=Mf, used=Mc - Mf >= cfg["min_gap"])
                    if not row["used"]:
                        rows.append(row); continue
                    if len(it["ic"]) != len(it["if_"]):
                        row["used"] = False; row["why"] = "length"; rows.append(row); continue
                    S_c = all_states(model, tok, [it["ic"]], alll)[0]; S_f = all_states(model, tok, [it["if_"]], alll)[0]
                    E = lambda M: (M - Mf) / (Mc - Mf)
                    o = others[int(rng.integers(len(others)))]; row["other_rule"] = o
                    for sname, layers in sites.items():
                        k = min(min(len(code[(l, r)]), len(code[(l, o)])) for l in layers); k = min(k, it["nseg"])
                        P = list(range(len(it["ic"]) - k, len(it["ic"])))
                        dirs = {"code": {l: unit(code[(l, r)][-k:]) for l in layers},
                                "other": {l: unit(code[(l, o)][-k:]) for l in layers},
                                "rand": {l: unit(rng.standard_normal((k, code[(l, r)].shape[1]))) for l in layers},
                                "full": {l: None for l in layers}}
                        for dn, D in dirs.items():
                            spec = {l: (P, D[l], S_f[l][P].astype(np.float64)) for l in layers}
                            row[f"{dn}|{sname}"] = E(margin(it["ic"], pr, spec))
                        sham = {l: (P, dirs["code"][l], S_c[l][P].astype(np.float64)) for l in layers}
                        row[f"sham|{sname}"] = E(margin(it["ic"], pr, sham))
                        # how much of the clean-flipped difference at P lies along u (fraction of squared norm)
                        d = [(S_c[l][P] - S_f[l][P]).astype(np.float64) for l in layers]
                        row[f"frac_along|{sname}"] = float(np.mean([((dd * dirs["code"][l]).sum(-1) ** 2).sum() / ((dd ** 2).sum() + 1e-12)
                                                                    for dd, l in zip(d, layers)]))
                    rows.append(row)
            log(f"[anec] {m} {r} done ({time.time() - t0:.0f}s)")
        dump(dict(model=m, rows=rows, sites={k: v for k, v in sites.items()}), path)
        del model
    log("[anec] done")


if __name__ == "__main__":
    main()
