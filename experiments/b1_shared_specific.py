"""Backlog 1: does the model-specific remainder of a subject state carry B's errors?

For each ordered pair (A -> B) at the M1-chosen layers (lA, lB):
  z_B         recipient's own subject state
  shared      = map_AB(z_A)      (the part of B's state predictable from A by the rotation)
  remainder   = z_B - shared
Linear probes (PCA-256 + logistic, C chosen on val) predict, on held-out subjects:
  T1  "B recalls the fact"                   (all facts of the selected relations)
  T2  "B recalls | A recalls"                (B-specific errors, conditioned on A knowing)
Inputs compared: z_B, shared, remainder, z_A, and the last-prompt-token state of B as a reference.
The map is fit exactly as in M1 (train facts both recall). No model is run.

    python -m experiments.b1_shared_specific --config configs/b1.yaml
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import yaml

from lab import align
from lab.data import counterfact as cf
from lab.extract import load_cache
from lab.probes import auc_ci, fit_probe, paired_auc_diff_ci
from experiments.m1_platos_key import cache_dir, excluded_ids
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/b1.yaml")
    ap.add_argument("--debug-val", action="store_true",
                    help="code check: score on val (val also picks C), use whatever sweep pairs exist; test untouched")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    run_dir = make_run_dir(cfg, os.path.join(ROOT, "runs", f"{cfg['date']}_{cfg['name']}"))
    log = Logger(os.path.join(run_dir, "log.txt"))
    m1 = os.path.join(ROOT, cfg["m1_run"])
    m1cfg = yaml.safe_load(open(os.path.join(m1, "config.yaml")))
    facts = cf.read_jsonl(os.path.join(ROOT, m1cfg["dataset"]["facts_path"]))
    sel = set(json.load(open(os.path.join(m1, "selection.json")))["relations"])
    cache = lambda m: cache_dir(m1cfg, m)  # noqa: E731
    split = np.array([f["split"] for f in facts])
    in_sel = np.array([f["relation"] in sel for f in facts])
    in_sel[list(excluded_ids(m1))] = False
    rel = np.array([f["relation"] for f in facts])
    out = {}
    recall, lastst, _st = {}, {}, {}
    for m in m1cfg["models"]:
        recall[m] = np.array(json.load(open(os.path.join(cache(m), "meta.json")))["recall"], bool)

    def layer(m, lyr):  # one layer at a time: all layers of 4 models would need ~4.5 GB
        if (m, lyr) not in _st:
            _st[(m, lyr)] = load_cache(cache(m), "subj", layers=[lyr])[0][0].astype(np.float64)
        return _st[(m, lyr)]
    keys = [k for k in sorted(os.listdir(os.path.join(m1, "sweep"))) if not k.startswith("selfswap") and k.endswith(".json")]
    n_models = len(m1cfg["models"])
    if not args.debug_val:
        assert len(keys) == n_models * (n_models - 1), f"M1 sweep incomplete: {len(keys)} pairs"
    eval_split = "val" if args.debug_val else "test"
    for key in keys:
        A, B = key[:-5].split("__")
        lA, lB = json.load(open(os.path.join(m1, "sweep", key)))["chosen"]
        both = recall[A] & recall[B] & in_sel
        tr_map = np.where(both & (split == "train"))[0]
        zA, zB = layer(A, lA), layer(B, lB)
        mp = align.fit_procrustes(zA[tr_map], zB[tr_map])
        shared = mp(zA)
        rem = zB - shared
        # primary decomposition (amended after val debug): best linear prediction of z_B from z_A.
        # The spread-scaled Procrustes map transfers facts but explains ~0 variance (val R2 -0.13..0.13),
        # so its "remainder" is not B's unpredictable part. Ridge alpha (relative to mean Gram eigenvalue)
        # is chosen on val R2 over pairs where both models recall.
        va_map = np.where(both & (split == "val"))[0]
        A0 = zA[tr_map] - zA[tr_map].mean(0)
        g = np.trace(A0.T @ A0) / A0.shape[1]

        def r2(P, Y):
            return float(1 - np.sum((Y - P) ** 2) / np.sum((Y - Y.mean(0)) ** 2))
        best = None
        for a in cfg["ridge_alphas"]:
            m_r = align.fit_ridge(zA[tr_map], zB[tr_map], alpha=a * g)
            v = r2(m_r(zA[va_map]), zB[va_map])
            if best is None or v > best[0]:
                best = (v, a, m_r)
        shared_r = best[2](zA)
        rem_r = zB - shared_r
        if (B, lB) not in lastst:  # recipient layer differs between pairs into the same B
            lastst[(B, lB)] = load_cache(cache(B), "last", layers=[lB])[0][0].astype(np.float64)
        feats = {"z_B": zB, "shared": shared, "remainder": rem, "shared_ridge": shared_r, "remainder_ridge": rem_r,
                 "z_A": zA, "B_last_token": lastst[(B, lB)]}
        ev = both & (split == eval_split)
        res = dict(layers=[lA, lB], n_map_train=len(tr_map), ridge_alpha=best[1], ridge_val_R2=best[0],
                   ridge_R2_eval=r2(shared_r[ev], zB[ev]),
                   var_explained=float(1 - np.sum((rem[tr_map] - rem[tr_map].mean(0)) ** 2)
                                       / np.sum((zB[tr_map] - zB[tr_map].mean(0)) ** 2)),
                   var_explained_test=float(1 - np.sum((rem[(split == eval_split) & both] - rem[(split == eval_split) & both].mean(0)) ** 2)
                                            / np.sum((zB[(split == eval_split) & both] - zB[(split == eval_split) & both].mean(0)) ** 2)))
        for task, mask in [("T1_B_recalls", in_sel), ("T2_B_recalls_given_A", in_sel & recall[A])]:
            y = recall[B]
            tr, va, te = (mask & (split == s) for s in ("train", "val", eval_split))
            scores, r = {}, {}
            for name, X in feats.items():
                p = fit_probe(X[tr], y[tr], X[va], y[va], n_pca=cfg["n_pca"], Cs=cfg["Cs"], seed=cfg["seed"])
                scores[name] = p["predict"](X[te])
                r[name] = dict(val_auc=p["val_auc"], C=p["C"], **auc_ci(y[te], scores[name], n_boot=cfg["n_boot"]))
            # relation-only baseline: per-relation train base rate
            rates = {q: y[tr & (rel == q)].mean() if (tr & (rel == q)).any() else y[tr].mean() for q in sel}
            base = np.array([rates[q] for q in rel[te]])
            r["relation_prior"] = auc_ci(y[te], base + 1e-9 * np.random.default_rng(0).standard_normal(len(base)), n_boot=cfg["n_boot"])
            r["diff_remainder_minus_shared"] = paired_auc_diff_ci(y[te], scores["remainder"], scores["shared"], n_boot=cfg["n_boot"])
            r["diff_zB_minus_remainder"] = paired_auc_diff_ci(y[te], scores["z_B"], scores["remainder"], n_boot=cfg["n_boot"])
            r["diff_remainder_ridge_minus_shared_ridge"] = paired_auc_diff_ci(
                y[te], scores["remainder_ridge"], scores["shared_ridge"], n_boot=cfg["n_boot"])
            res[task] = r
        out[f"{A}__{B}"] = res
        log(f"{A}->{B} L{lA}/{lB} R2 procr={res['var_explained_test']:.2f} ridge={res['ridge_R2_eval']:.2f} (a={best[1]}) " + " | ".join(
            f"{t}: " + " ".join(f"{k}={res[t][k]['auc']:.3f}" for k in list(feats) + ["relation_prior"])
            for t in ("T1_B_recalls", "T2_B_recalls_given_A")))
    dump(out, os.path.join(run_dir, "results.json"))
    # summary
    summ = {}
    for t in ("T1_B_recalls", "T2_B_recalls_given_A"):
        summ[t] = {k: float(np.median([v[t][k]["auc"] for v in out.values()]))
                   for k in ["z_B", "shared", "remainder", "shared_ridge", "remainder_ridge", "z_A", "B_last_token",
                             "relation_prior"]}
        summ[t]["pairs_remainder_gt_shared"] = int(sum(v[t]["diff_remainder_minus_shared"]["lo"] > 0 for v in out.values()))
        summ[t]["pairs_shared_gt_remainder"] = int(sum(v[t]["diff_remainder_minus_shared"]["hi"] < 0 for v in out.values()))
    for t in ("T1_B_recalls", "T2_B_recalls_given_A"):
        summ[t]["pairs_remainder_ridge_gt_shared_ridge"] = int(sum(v[t]["diff_remainder_ridge_minus_shared_ridge"]["lo"] > 0 for v in out.values()))
        summ[t]["pairs_shared_ridge_gt_remainder_ridge"] = int(sum(v[t]["diff_remainder_ridge_minus_shared_ridge"]["hi"] < 0 for v in out.values()))
    summ["median_R2_ridge"] = float(np.median([v["ridge_R2_eval"] for v in out.values()]))
    summ["median_R2_test"] = float(np.median([v["var_explained_test"] for v in out.values()]))
    dump(summ, os.path.join(run_dir, "summary.json"))
    log(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
