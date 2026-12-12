"""R1 (phase-1 close-out): which directions of the recipient's subject state does self-swap depend on?

Puzzle: Procrustes R^2 of donor->recipient subject states is ~0 (B1), yet transfer ~ self-swap (M1).
Hypothesis H-011: recall reads a low-dimensional subspace of B's state; alignment is good inside it and
poor elsewhere, which R^2 over all dimensions hides.

Readout subspace U_k: top-k right singular vectors of the gradients of log P(answer's first token) w.r.t.
the patched state at l_B, computed at self-swap operating points on TRAIN swaps (lab.patch.grad_at_patch).
Comparators: top-k PCA directions of B's own train states; random k-dim subspaces.
Patch vectors on TEST swaps (mu = B's train mean, P = projector):
  in:  mu + P (z - mu)        out: mu + (I - P)(z - mu)
for z = B's own state (self) and z = Procrustes-mapped donor state (transfer). Also R^2 inside/outside.
Pre-registration: FINDINGS 2026-12-12 (R1 entry). Run once on test.

    python3 -m experiments.r1_readout_subspace --config configs/r1.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import yaml

from experiments.m1_platos_key import cache_dir, excluded_ids
from lab import align, models
from lab.data import counterfact as cf
from lab.extract import load_cache
from lab.metrics import bootstrap_mean_ci
from lab.patch import grad_at_patch
from lab.runs import Logger, dump, make_run_dir
from lab.swaps import build_swaps, run_patched

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def projector(U):
    return U.T @ U  # U: k x d orthonormal rows


def r2(P, Yhat, Y, mu):
    """R^2 of Yhat for Y inside the subspace with projector P (centred at mu)."""
    E = (Yhat - Y) @ P
    V = (Y - mu) @ P
    return float(1 - (E ** 2).sum() / (V ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/r1.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    run_dir = make_run_dir(cfg, os.path.join(ROOT, "runs", f"{cfg['date']}_{cfg['name']}"))
    log = Logger(os.path.join(run_dir, "log.txt"))
    m1 = os.path.join(ROOT, cfg["m1_run"])
    m1cfg = yaml.safe_load(open(os.path.join(m1, "config.yaml")))
    facts = cf.read_jsonl(os.path.join(ROOT, m1cfg["dataset"]["facts_path"]))
    sel = set(json.load(open(os.path.join(m1, "selection.json")))["relations"])
    bad = excluded_ids(m1)
    split = np.array([f["split"] for f in facts])
    ok = np.array([f["relation"] in sel and f["id"] not in bad for f in facts])
    metas = {m: json.load(open(os.path.join(cache_dir(m1cfg, m), "meta.json"))) for m in m1cfg["models"]}
    recall = {m: np.array(metas[m]["recall"], bool) for m in metas}
    results = {}
    for key in cfg["pairs"]:
        path = os.path.join(run_dir, f"{key}.json")
        if os.path.exists(path):
            results[key] = json.load(open(path))
            continue
        t0 = time.time()
        A, B = key.split("__")
        lA, lB = json.load(open(os.path.join(m1, "sweep", f"{key}.json")))["chosen"]
        SA = load_cache(cache_dir(m1cfg, A), "subj", layers=[lA])[0][0].astype(np.float64)
        SB = load_cache(cache_dir(m1cfg, B), "subj", layers=[lB])[0][0].astype(np.float64)
        both = ok & recall[A] & recall[B]
        tr = np.where(both & (split == "train"))[0]
        M = align.fit_procrustes(SA[tr], SB[tr])
        mu = SB[tr].mean(0)
        rng = np.random.default_rng(cfg["seed"])
        tr_sw = build_swaps(facts, set(tr.tolist()), "train", rng, max_n=cfg["n_grad"])
        te_sw = build_swaps(facts, set(np.where(both & (split == a.split))[0].tolist()), a.split, rng, max_n=cfg["n_test"])
        model, tok = models.load(B)
        pos_of = metas[B]["subj_pos"]
        G = grad_at_patch(model, tok, [facts[s]["prompt"] for s, _ in tr_sw], [pos_of[s] for s, _ in tr_sw],
                          [SB[t] for _, t in tr_sw], lB, [facts[t]["answer"] for _, t in tr_sw], cfg["grad_batch"])
        d = SB.shape[1]
        Ug = align.svd_robust(G)[2]  # rows = gradient directions, by singular value
        Up = align.svd_robust(SB[tr] - mu)[2]
        spec = (align.svd_robust(G)[1] ** 2)
        spec = spec / spec.sum()
        subspaces = {}
        for k in cfg["ks"]:
            subspaces[f"grad{k}"] = Ug[:k]
            subspaces[f"pca{k}"] = Up[:k]
            Q, _ = np.linalg.qr(rng.standard_normal((d, k)))
            subspaces[f"rand{k}"] = Q.T
        S = [s for s, _ in te_sw]
        T = [t for _, t in te_sw]
        z_self = SB[T]
        z_tr = M(SA[T])
        conds = {"self_full": z_self, "transfer_full": z_tr, "ctrl_mean_key": np.repeat(mu[None], len(T), 0)}
        align_r2 = {"full": r2(np.eye(d), z_tr, z_self, mu)}
        for name, U in subspaces.items():
            P = projector(U)
            conds[f"self_in_{name}"] = mu + (z_self - mu) @ P
            if name.startswith("grad"):
                conds[f"self_out_{name}"] = mu + (z_self - mu) @ (np.eye(d) - P)
                conds[f"transfer_in_{name}"] = mu + (z_tr - mu) @ P
                conds[f"transfer_out_{name}"] = mu + (z_tr - mu) @ (np.eye(d) - P)
                align_r2[f"in_{name}"] = r2(P, z_tr, z_self, mu)
                align_r2[f"out_{name}"] = r2(np.eye(d) - P, z_tr, z_self, mu)
            elif name.startswith("pca"):
                conds[f"transfer_in_{name}"] = mu + (z_tr - mu) @ P
                align_r2[f"in_{name}"] = r2(P, z_tr, z_self, mu)
        prompts = [facts[s]["prompt"] for s in S] * len(conds)
        pos = [pos_of[s] for s in S] * len(conds)
        vecs = [v for V in conds.values() for v in V]
        ans = [facts[t]["answer"] for t in T] * len(conds)
        hit, _, _ = run_patched(model, tok, prompts, pos, vecs, lB, ans, cfg["batch_size"])
        hit = hit.reshape(len(conds), len(T))
        groups = [facts[s]["subject"] for s in S]
        acc = {c: bootstrap_mean_ci(h.astype(float), groups, n_boot=cfg["n_boot"]) for c, h in zip(conds, hit)}
        out = dict(layers=[lA, lB], n_grad=len(tr_sw), n_test=len(T), acc=acc, align_r2=align_r2,
                   grad_spectrum_top=[float(x) for x in spec[:256]],
                   grad_k_for_90pct=int(np.searchsorted(np.cumsum(spec), 0.9) + 1))
        dump(out, path)
        results[key] = out
        del model
        log(f"[r1] {key} L{lA}/{lB} ({time.time() - t0:.0f}s) "
            + " ".join(f"{c}={v['mean']:.3f}" for c, v in acc.items()) + " | R2 "
            + " ".join(f"{c}={v:.2f}" for c, v in align_r2.items()))
    summ = {}
    conds = sorted({c for r in results.values() for c in r["acc"]})
    for c in conds:
        summ[c] = float(np.median([r["acc"][c]["mean"] for r in results.values()]))
    for c in sorted({c for r in results.values() for c in r["align_r2"]}):
        summ["R2_" + c] = float(np.median([r["align_r2"][c] for r in results.values()]))
    dump(dict(pairs=results, summary=summ), os.path.join(run_dir, "results.json"))
    log(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
