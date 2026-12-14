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

        def matched(d, u):
            dh = unit(d); s = np.clip(((d * u).sum(-1) / (np.linalg.norm(d, axis=-1) + 1e-12)) ** 2, 0, 1)
            r = rng.standard_normal(d.shape)
            for v in (dh, u):  # Gram-Schmidt per position against d^ and the part of u orthogonal to d^
                v2 = unit(v - (v * dh).sum(-1, keepdims=True) * dh) if v is u else v
                r = r - (r * v2).sum(-1, keepdims=True) * v2
            r = unit(r)
            return np.sqrt(s)[:, None] * dh + np.sqrt(1 - s)[:, None] * r, s
        rows = []
        for r in rules:
            for it in targets(tok, r, "nl", ab):
                pr = (it["a_c"], it["a_f"])
                Mc, Mf = margin(it["ic"], pr), margin(it["if_"], pr)
                row = dict(rule=r, ab=it["ab"], Mc=Mc, Mf=Mf, used=Mc - Mf >= cfg["min_gap"])
                if not row["used"]:
                    rows.append(row); continue
                S_c = all_states(model, tok, [it["ic"]], layers)[0]; S_f = all_states(model, tok, [it["if_"]], layers)[0]
                k = min(min(len(code[(l, r)]) for l in layers), it["nseg"])
                P = list(range(len(it["ic"]) - k, len(it["ic"])))
                E = lambda M: (M - Mf) / (Mc - Mf)
                U = {l: unit(code[(l, r)][-k:]) for l in layers}
                D = {l: (S_c[l][P] - S_f[l][P]).astype(np.float64) for l in layers}
                dirs = {"code": U, "dfull": {l: unit(D[l]) for l in layers}}
                shares = []
                for nm in ("matched", "matched2"):
                    W = {}
                    for l in layers:
                        W[l], s = matched(D[l], U[l]); shares.append(float(np.mean(s)))
                    dirs[nm] = W
                row["share"] = float(np.mean(shares))
                row["cos_w_u"] = float(np.mean([np.mean(np.abs((dirs["matched"][l] * U[l]).sum(-1))) for l in layers]))
                for nm, Dd in dirs.items():
                    spec = {l: (P, Dd[l], S_f[l][P].astype(np.float64)) for l in layers}
                    row[nm] = E(margin(it["ic"], pr, spec))
                rows.append(row)
            log(f"[anec2] {m} {r} done ({time.time() - t0:.0f}s)")
        dump(dict(model=m, rows=rows), path)
        del model
    log("[anec2] done")


if __name__ == "__main__":
    main()
