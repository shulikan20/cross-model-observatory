"""GC-1b: relation-label permutation audit of H-033's cross-type 2v2 (FINDINGS 2026-12-14 'Expectations: GC-1b').
Same folds, centring and ridge as experiments.p2_relations.two_v_two_pairs; the LM side's 8 relation labels are
permuted (consistently for fit and test pairs) to build the null. The source-side ridge solve is shared across
permutations (it does not depend on the destination), so each permutation costs only small matrix products.

    python3 -m experiments.p2_relations_calib --split confirm     # Mac (cache/relations_v2, cache/relations_words_v1)
"""
import argparse
import itertools
import json
import os

import numpy as np

import experiments.p2_relations as R
from lab.calib import calibrate, holm
from lab.runs import Logger, dump

IMG = ["dinov2s|cls", "dinov2s|mean", "vit-sup|cls", "vit-sup|mean"]
FLOORS = ["pixels", "pixels-rgb", "vit-rand|cls", "vit-rand|mean"]
CLIP = ["clip-vis|cls", "clip-vis|mean"]
TR = ["qwen1.5b", "qwen3b", "smollm1.7b", "olmo1b"]
CEIL_LM = ["qwen1.5b", "smollm1.7b", "olmo1b"]


class Folds:
    """Source-side precomputation for every leave-two-out fold."""

    def __init__(self, a_s, b_s, lam=1.0):
        nR = a_s.shape[1]; self.nR = nR; self.f = {}
        for r1, r2 in itertools.combinations(range(nR), 2):
            keep = [q for q in range(nR) if q not in (r1, r2)]
            c = lambda A: A - A[:, keep].mean(1, keepdims=True)
            As, Bs = c(a_s), c(b_s)
            X = As[:, keep].reshape(-1, As.shape[-1]); mx = X.mean(0); Xc = X - mx
            G = Xc.T @ Xc
            P = np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), Xc.T)  # ds x N
            self.f[(r1, r2)] = (keep, (Bs[:, r1] - mx) @ P, (Bs[:, r2] - mx) @ P)

    def score(self, a_d, b_d, perm):
        """2v2 per relation pair (vision indexing) with destination relations permuted: vision q <-> LM perm[q]."""
        Ad, Bd = a_d[:, perm], b_d[:, perm]
        cos = lambda x, y: np.sum(x * y, 1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1) + 1e-12)
        out = {}
        for (r1, r2), (keep, Q1, Q2) in self.f.items():
            c = lambda A: A - A[:, keep].mean(1, keepdims=True)
            A_, B_ = c(Ad), c(Bd)
            Y = A_[:, keep].reshape(-1, A_.shape[-1]); my = Y.mean(0); Yc = Y - my
            p1, p2 = Q1 @ Yc + my, Q2 @ Yc + my; t1, t2 = B_[:, r1], B_[:, r2]
            out[(r1, r2)] = float(np.mean(cos(p1, t1) + cos(p2, t2) > cos(p1, t2) + cos(p2, t1)))
        return out


def cross_mean(pp):
    return float(np.mean([x for k, x in pp.items() if k not in R.ANTONYM]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="confirm")
    ap.add_argument("--n_perm", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    R.V2, R.VCACHE = True, os.path.join(R.ROOT, "cache", "relations_v2")
    run = os.path.join(R.ROOT, "runs", "p2-geo-calib"); os.makedirs(run, exist_ok=True)
    log = Logger(os.path.join(run, "log_relations.txt"))
    S = R.stimuli(n_jitter=4)
    F = R.load_feats(S, log)
    pf = sorted({s["pair"] for s in S if s["split"] == "fit" and s["y"] != "jar"})
    pt = sorted({s["pair"] for s in S if s["split"] == a.split and s["y"] != "jar"})
    RAW = {k: (R.raw_vectors(R.scene_table(S, X), pf), R.raw_vectors(R.scene_table(S, X), pt)) for k, X in F.items()}
    rng = np.random.default_rng(a.seed)
    perms = [rng.permutation(8) for _ in range(a.n_perm)]
    ident = np.arange(8)
    part = os.path.join(run, f"relations_{a.split}_cells.json")   # resumable: finished cells are kept and skipped
    cells = json.load(open(part)) if os.path.exists(part) else {}
    jobs = [(v, m) for v in IMG + FLOORS + CLIP for m in TR]
    jobs += [(v, "rand:qwen1.5b") for v in IMG]
    jobs += [(x, y) for x in CEIL_LM for y in CEIL_LM if x != y]
    jobs += [("dinov2s|cls", "vit-sup|cls"), ("vit-sup|cls", "dinov2s|cls")]
    folds = {}
    for v, m in jobs:
        if f"{v}~{m}" in cells:
            continue
        if v not in folds:
            folds[v] = Folds(*RAW[v])
        fo = folds[v]
        obs = fo.score(*RAW[m], ident)
        null = [cross_mean(fo.score(*RAW[m], p)) for p in perms]
        r = calibrate(cross_mean(obs), null)
        r.update(antonym=float(np.mean([obs[k] for k in R.ANTONYM])), null_mean=float(np.mean(null)))
        cells[f"{v}~{m}"] = r
        log(f"[gc1b] {a.split} {v} -> {m}: cross {r['s']:.3f} tau {r['tau']:.3f} null mean {r['null_mean']:.3f} "
            f"p {r['p']:.4f} s_cal {r['s_cal']:.3f}")
        json.dump(cells, open(part + ".tmp", "w")); os.replace(part + ".tmp", part)
    io = [f"{v}~{m}" for v in IMG for m in TR]
    adj = holm([cells[k]["p"] for k in io])
    fl = {v: float(np.mean([cells[f"{v}~{m}"]["s_cal"] for m in TR])) for v in FLOORS}
    img_cal = float(np.mean([cells[k]["s_cal"] for k in io]))
    lm_ceil = float(np.mean([cells[f"{x}~{y}"]["s_cal"] for x in CEIL_LM for y in CEIL_LM if x != y]))
    vis_ceil = float(np.mean([cells["dinov2s|cls~vit-sup|cls"]["s_cal"], cells["vit-sup|cls~dinov2s|cls"]["s_cal"]]))
    summ = dict(holm_sig=int(np.sum(adj < 0.05)), image_only_mean_s=float(np.mean([cells[k]["s"] for k in io])),
                image_only_mean_cal=img_cal, floors_mean_cal=fl,
                rule1=bool(np.sum(adj < 0.05) >= 13), rule2=bool(img_cal >= max(fl.values()) + 0.10),
                tau_image_only=[cells[k]["tau"] for k in io],
                rand_lm_cal=[cells[f"{v}~rand:qwen1.5b"]["s_cal"] for v in IMG],
                clip_mean_cal=float(np.mean([cells[f"{v}~{m}"]["s_cal"] for v in CLIP for m in TR])),
                lm_ceiling_cal=lm_ceil, vis_ceiling_cal=vis_ceil,
                frac_of_ceiling=img_cal / np.sqrt(lm_ceil * vis_ceil) if lm_ceil * vis_ceil > 0 else None)
    summ["survives"] = summ["rule1"] and summ["rule2"]
    summ["R2_floor_positive"] = bool(max(fl.values()) > 0)
    summ["R3_tau_ge_0.60"] = int(sum(t >= 0.60 for t in summ["tau_image_only"]))
    log(f"[gc1b] summary {json.dumps(summ)}")
    dump(dict(split=a.split, n_perm=a.n_perm, n_test_pairs=len(pt), cells=cells, summary=summ),
         os.path.join(run, f"results_relations_{a.split}.json"))


if __name__ == "__main__":
    main()
