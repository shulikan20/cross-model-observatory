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
    states, recall, lastst = {}, {}, {}
    for m in m1cfg["models"]:
        s, meta = load_cache(cache(m), "subj")
        states[m] = s
        recall[m] = np.array(meta["recall"], bool)
    for key in sorted(os.listdir(os.path.join(m1, "sweep"))):
        if key.startswith("selfswap"):
            continue
        A, B = key[:-5].split("__")
        lA, lB = json.load(open(os.path.join(m1, "sweep", key)))["chosen"]
        both = recall[A] & recall[B] & in_sel
        tr_map = np.where(both & (split == "train"))[0]
        mp = align.fit_procrustes(states[A][lA][tr_map], states[B][lB][tr_map])
        zA = states[A][lA].astype(np.float64)
        zB = states[B][lB].astype(np.float64)
        shared = mp(zA)
        rem = zB - shared
        if B not in lastst:
            lastst[B] = load_cache(cache(B), "last", layers=[lB])[0][0].astype(np.float64)
        feats = {"z_B": zB, "shared": shared, "remainder": rem, "z_A": zA, "B_last_token": lastst[B]}
        res = dict(layers=[lA, lB], n_map_train=len(tr_map),
                   var_explained=float(1 - np.sum((rem[tr_map] - rem[tr_map].mean(0)) ** 2)
                                       / np.sum((zB[tr_map] - zB[tr_map].mean(0)) ** 2)),
                   var_explained_test=float(1 - np.sum((rem[(split == 'test') & both] - rem[(split == 'test') & both].mean(0)) ** 2)
                                            / np.sum((zB[(split == 'test') & both] - zB[(split == 'test') & both].mean(0)) ** 2)))
        for task, mask in [("T1_B_recalls", in_sel), ("T2_B_recalls_given_A", in_sel & recall[A])]:
            y = recall[B]
            tr, va, te = (mask & (split == s) for s in ("train", "val", "test"))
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
            res[task] = r
        out[f"{A}__{B}"] = res
        log(f"{A}->{B} L{lA}/{lB} R2={res['var_explained_test']:.2f} " + " | ".join(
            f"{t}: " + " ".join(f"{k}={res[t][k]['auc']:.3f}" for k in list(feats) + ["relation_prior"])
            for t in ("T1_B_recalls", "T2_B_recalls_given_A")))
    dump(out, os.path.join(run_dir, "results.json"))
    # summary
    summ = {}
    for t in ("T1_B_recalls", "T2_B_recalls_given_A"):
        summ[t] = {k: float(np.median([v[t][k]["auc"] for v in out.values()]))
                   for k in ["z_B", "shared", "remainder", "z_A", "B_last_token", "relation_prior"]}
        summ[t]["pairs_remainder_gt_shared"] = int(sum(v[t]["diff_remainder_minus_shared"]["lo"] > 0 for v in out.values()))
        summ[t]["pairs_shared_gt_remainder"] = int(sum(v[t]["diff_remainder_minus_shared"]["hi"] < 0 for v in out.values()))
    summ["median_R2_test"] = float(np.median([v["var_explained_test"] for v in out.values()]))
    dump(summ, os.path.join(run_dir, "summary.json"))
    log(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
