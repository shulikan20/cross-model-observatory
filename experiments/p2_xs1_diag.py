"""XS-1 diagnosis (exploratory, after the test look; FINDINGS 2026-12-16): is the overlap between the size (maxmin) code
and the opswap code already present INSIDE each recipient, or created by the cross-model map?

Per recipient B (test cache, layer frac_b):
  causal   E of B's own maxmin code (reference) and of B's own opswap code, norm-matched to the maxmin code, added at
           B's flipped twins exactly as in XS-1 (alpha 1). If own-opswap moves B's size read-out, the 'other'
           baseline in XS-1 was not a clean specificity control for that recipient.
  geometry cos(own maxmin, own opswap) at lb; and for each trained donor A at its selected layer:
           cos(M(code_A), own maxmin), cos(M(other_A), own maxmin), cos(M(code_A), M(other_A)).

    python3 -u -m experiments.p2_xs1_diag --config configs/p2_xs1_test.yaml --out runs/p2-xs1-diag
"""
import argparse, json, os, time

import numpy as np
import torch
import yaml

from experiments.p2_rule_locus import last_logprobs, replace_states
from experiments.p2_stitch import layer_for
from experiments.p2_xs1 import code_of, extract, fit_map
from lab import models

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def cos(a, b):
    k = min(len(a), len(b)); a, b = a[-k:].ravel(), b[-k:].ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(ROOT, args.config)))
    out = os.path.join(ROOT, args.out); os.makedirs(out, exist_ok=True)
    cache = os.path.join(ROOT, cfg["cache"])
    recips = list(cfg["donors"].keys())
    X = {m: extract(cfg, m, cache) for m in recips}
    res = {}
    for B in recips:
        t0 = time.time()
        lb = layer_for(X[B]["L"], cfg["frac_b"])
        own = code_of(X[B], "operator/maxmin", lb); own_o = code_of(X[B], "operator/opswap", lb)
        r = {"layer_b": lb, "cos_own_maxmin_opswap": cos(own, own_o), "donors": {}}
        for A in [a for a in cfg["donors"][B] if not a.startswith(("rand", "emb:"))]:
            la = layer_for(X[A]["L"], cfg["selected"][B][A])
            M, _ = fit_map(X[A], X[B], la, lb, cfg["pca_k"], np.random.default_rng(cfg["seed"]))
            mc, mo = M(code_of(X[A], "operator/maxmin", la)), M(code_of(X[A], "operator/opswap", la))
            r["donors"][A] = {"layer_a": la, "cos_Mcode_own": cos(mc, own), "cos_Mother_own": cos(mo, own),
                              "cos_Mcode_Mother": cos(mc, mo),
                              "cos_codeA_otherA_native": cos(code_of(X[A], "operator/maxmin", la),
                                                             code_of(X[A], "operator/opswap", la))}
        model, tok = models.load(B); dev = next(model.parameters()).device

        def margin(ids, pr, Q=None, vecs=None):
            x = torch.tensor([ids], device=dev)
            if Q is None:
                lp = last_logprobs(model, x)[0]
            else:
                T = len(ids); mask = torch.zeros(1, T, dtype=torch.bool); mask[0, Q] = True
                new = torch.zeros(1, T, vecs.shape[1]); new[0, Q] = torch.tensor(vecs, dtype=torch.float32)
                with replace_states(model, lb, mask.to(dev), new.to(dev)):
                    lp = last_logprobs(model, x)[0]
            return float(lp[pr[0]] - lp[pr[1]])

        rows = []
        for p in X[B]["ev"]:
            pr = (p["a_c"], p["a_f"]); Mc, Mf = margin(p["ic"], pr), margin(p["if_"], pr)
            if Mc - Mf < cfg["min_gap"]:
                continue
            k = min(len(p["q"]), len(own), len(own_o)); Q = p["q"][-k:]
            fb = p["f"][lb][-k:].astype(np.float64)
            E = lambda M_: (M_ - Mf) / (Mc - Mf)  # noqa: E731
            vo = own_o[-k:] * (np.linalg.norm(own[-k:]) / (np.linalg.norm(own_o[-k:]) + 1e-12))
            rows.append(dict(target=p["key"].split("/")[1], own=E(margin(p["if_"], pr, Q, fb + own[-k:])),
                             own_opswap=E(margin(p["if_"], pr, Q, fb + vo))))
        for T in sorted({x["target"] for x in rows}):
            rr = [x for x in rows if x["target"] == T]
            r[T] = {"n": len(rr), "E_own": float(np.mean([x["own"] for x in rr])),
                    "E_own_opswap": float(np.mean([x["own_opswap"] for x in rr])),
                    "ratio": float(np.mean([x["own_opswap"] for x in rr]) / np.mean([x["own"] for x in rr]))}
        r["rows"] = rows
        res[B] = r
        print(time.strftime("%H:%M:%S"), B, json.dumps({k: v for k, v in r.items() if k != "rows"}), flush=True)
        del model
    json.dump(res, open(os.path.join(out, "diag.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
