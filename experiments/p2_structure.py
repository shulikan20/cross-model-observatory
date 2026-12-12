"""Phase 2, step 2: structure cartography on the stimulus-bank caches (cache/bank_v1/<model>/).

Computes, with no new forward passes:
  (a) layer x layer agreement maps for model pairs: linear CKA, RSA, mKNN (k=10) on English concept rows +
      relation heads/tails; and, for the 4 phase-1 models, the Spearman correlation of each map with the M1
      transfer grid (functional measure, runs/2026-12-11_m1-platos-key-v4/sweep/).
  (b) geometric "best partner layer" per donor layer vs the functional (M1) best partner: is the
      deep-donor -> shallow-recipient offset visible geometrically?
  (c) language band: per model and layer, EN -> {de, uk, ru, fr} translation retrieval among concepts
      (cosine after per-language mean-centring); chance = 1 / n_concepts.
  (d) senses: per model and layer, margin = mean cos(same word, same sense) - mean cos(same word, other sense).
  (e) nature vs convention: per-item cross-model neighbourhood agreement (kNN overlap) by basis.
  (f) relation offsets: offset consistency per relation and layer, by basis.
Writes runs/p2_structure/results.json and the Atlas view runs/views/layer_matrix_bank_v1.json.
Pre-registration: FINDINGS 2026-12-12 15:00.     python3 -m experiments.p2_structure
"""
from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np
from scipy.stats import spearmanr

from experiments.p2_bank_extract import cache_dir
from lab.extract import load_cache
from lab.metrics import bootstrap_mean_ci
from lab.runs import Logger, dump
from lab.similarity import linear_cka, mknn, offset_consistency, rsa, sink_mask

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TRAINED = ["qwen0.5b", "qwen1.5b", "qwen3b", "smollm360m", "smollm1.7b", "olmo1b", "pythia410m", "pythia1.4b"]
RANDOM = ["rand:qwen1.5b", "rand:pythia410m"]
M1 = ["qwen1.5b", "smollm1.7b", "olmo1b", "qwen3b"]
LANGS = ["de", "uk", "ru", "fr"]


def load(m):
    X, meta = load_cache(cache_dir(m), "subj")
    return X.astype(np.float64), meta  # (L+1, n, d)


def nn_retrieval(Q, K):
    """Fraction of rows i whose nearest neighbour (cosine) of Q[i] among K rows is K[i]."""
    Qn = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    Kn = K / np.linalg.norm(K, axis=1, keepdims=True)
    return float((np.argmax(Qn @ Kn.T, 1) == np.arange(len(Q))).mean())


def knn_sets(X, k=10):
    Xn = (X - X.mean(0))
    Xn = Xn / np.linalg.norm(Xn, axis=1, keepdims=True)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)
    return np.argsort(-S, 1)[:, :k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(TRAINED + RANDOM))
    ap.add_argument("--layer-stride", type=int, default=1)
    a = ap.parse_args()
    out_dir = os.path.join(ROOT, "runs", "p2_structure")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "runs", "views"), exist_ok=True)
    log = Logger(os.path.join(out_dir, "log.txt"))
    rows = [json.loads(line) for line in open(os.path.join(ROOT, "data", "stimuli", "bank_v1.jsonl"))]
    ms = [m for m in a.models.split(",") if os.path.exists(os.path.join(cache_dir(m), "meta.json"))]
    log(f"[structure] models with caches: {ms}")
    H = {}
    for m in ms:
        H[m], _ = load(m)
    idx_core = [i for i, r in enumerate(rows) if r["type"] in ("concept",) and r["category"] != "invented"]
    idx_rel_h = [i for i, r in enumerate(rows) if r["type"] in ("relation", "relation_tail")]
    core = idx_core + idx_rel_h
    # outlier rows (any model, any layer >= 1): drop everywhere (D-012b / D-014)
    keep = np.ones(len(core), bool)
    for m in ms:
        for lyr in range(1, H[m].shape[0]):
            keep &= sink_mask(H[m][lyr][core], ratio=5.0)
    core = [c for c, k in zip(core, keep) if k]
    log(f"[structure] core rows {len(core)} (dropped {int((~keep).sum())} outlier rows)")
    res = dict(models=ms, n_core=len(core), pairs={}, language={}, senses={}, basis={}, offsets={})

    # (a) + (b) layer x layer maps
    view = dict(kind="layer_matrix", models=ms, metrics={"cka": {}, "rsa": {}, "mknn": {}}, functional={})
    for A, B in itertools.permutations(ms, 2):
        if A > B and not (A in M1 and B in M1):
            continue  # symmetric metrics: one order is enough unless the functional grid needs both
        LA = range(0, H[A].shape[0], a.layer_stride)
        LB = range(0, H[B].shape[0], a.layer_stride)
        mats = {k: np.zeros((len(LA), len(LB))) for k in ("cka", "rsa", "mknn")}
        for i, la in enumerate(LA):
            XA = H[A][la][core]
            for j, lb in enumerate(LB):
                XB = H[B][lb][core]
                mats["cka"][i, j] = linear_cka(XA, XB)
                mats["rsa"][i, j] = rsa(XA, XB)
                mats["mknn"][i, j] = mknn(XA, XB, k=10)
        key = f"{A}|{B}"
        for k in mats:
            view["metrics"][k][key] = mats[k].round(4).tolist()
        entry = {}
        # geometric best partner per donor layer (relative depth)
        LBn = H[B].shape[0] - 1
        LAn = H[A].shape[0] - 1
        for k in mats:
            best = [LB[int(np.argmax(mats[k][i]))] / LBn for i in range(len(LA))]
            entry[f"{k}_best_partner_depth"] = best
            entry[f"{k}_mean_abs_depth_offset"] = float(np.mean(np.abs(np.array(best) - np.array(LA) / LAn)))
        sp = os.path.join(ROOT, "runs", "2026-12-11_m1-platos-key-v4", "sweep", f"{A}__{B}.json")
        if os.path.exists(sp):
            s = json.load(open(sp))
            cells = [(int(x), int(y), v) for kk, v in s["grid"].items() for x, y in [kk.split(",")]]
            f = {}
            for k in mats:
                g = [mats[k][list(LA).index(x), list(LB).index(y)] for x, y, _ in cells if x in LA and y in LB]
                t = [v for x, y, _v in cells if x in LA and y in LB for v in [_v]]
                f[f"spearman_{k}_vs_transfer"] = float(spearmanr(g, t)[0])
                ia, ib = np.unravel_index(np.argmax(mats[k]), mats[k].shape)
                f[f"{k}_argmax_cell"] = [LA[ia], LB[ib]]
            f["transfer_argmax_cell"] = s["chosen"]
            entry["functional"] = f
            view["functional"][key] = f
        res["pairs"][key] = entry
        log(f"[structure] {key} done " + (json.dumps(entry.get("functional", {}))[:200]))

    # (c) language band
    tr_rows = {r["id"]: i for i, r in enumerate(rows)}
    concepts = [r["concept"] for r in rows if r["type"] == "concept" and all(f"c:{r['concept']}:{lg}" in tr_rows for lg in LANGS)]
    en = [tr_rows[f"c:{c}"] for c in concepts]
    for m in ms:
        curve = {lg: [] for lg in LANGS}
        for lyr in range(H[m].shape[0]):
            E = H[m][lyr][en]
            E = E - E.mean(0)
            for lg in LANGS:
                T = H[m][lyr][[tr_rows[f"c:{c}:{lg}"] for c in concepts]]
                curve[lg].append(nn_retrieval(E, T - T.mean(0)))
        res["language"][m] = dict(n=len(concepts), chance=1 / len(concepts), curve=curve,
                                  peak={lg: [int(np.argmax(v)), float(np.max(v))] for lg, v in curve.items()})
        log(f"[structure] language {m}: " + " ".join(f"{lg} peak L{p[0]}={p[1]:.2f}" for lg, p in res["language"][m]["peak"].items()))

    # (d) senses
    srows = [(i, r) for i, r in enumerate(rows) if r["type"] == "sense"]
    for m in ms:
        margins = []
        for lyr in range(H[m].shape[0]):
            X = H[m][lyr][[i for i, _ in srows]]
            X = X - X.mean(0)
            Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
            S = Xn @ Xn.T
            same, other = [], []
            for p, q in itertools.combinations(range(len(srows)), 2):
                rp, rq = srows[p][1], srows[q][1]
                if rp["concept"] != rq["concept"]:
                    continue
                (same if rp["sense"] == rq["sense"] else other).append(S[p, q])
            margins.append(float(np.mean(same) - np.mean(other)))
        res["senses"][m] = dict(margin=margins, peak=[int(np.argmax(margins)), float(np.max(margins))])
        log(f"[structure] senses {m}: peak margin L{res['senses'][m]['peak'][0]} = {res['senses'][m]['peak'][1]:.3f}")

    # (e) nature vs convention: per-item kNN overlap across trained models at relative depth 0.5
    con_idx = [i for i in idx_core if rows[i]["basis"] in ("nature", "convention")]
    tm = [m for m in ms if m in TRAINED]
    if len(tm) >= 2:
        sets = {m: knn_sets(H[m][int(round(0.5 * (H[m].shape[0] - 1)))][idx_core], k=10) for m in tm}
        pos = {i: k for k, i in enumerate(idx_core)}
        per_item = []
        for i in con_idx:
            ov = [len(set(sets[x][pos[i]]) & set(sets[y][pos[i]])) / 10 for x, y in itertools.combinations(tm, 2)]
            per_item.append(np.mean(ov))
        per_item = np.array(per_item)
        basis = np.array([rows[i]["basis"] for i in con_idx])
        res["basis"] = {b: bootstrap_mean_ci(per_item[basis == b], n_boot=2000) for b in ("nature", "convention")}
        rng = np.random.default_rng(0)
        diffs = []
        for _ in range(2000):
            bn = rng.choice(per_item[basis == "nature"], (basis == "nature").sum())
            bc = rng.choice(per_item[basis == "convention"], (basis == "convention").sum())
            diffs.append(bn.mean() - bc.mean())
        res["basis"]["diff_nature_minus_convention"] = dict(mean=float(per_item[basis == "nature"].mean() - per_item[basis == "convention"].mean()),
                                                            lo=float(np.percentile(diffs, 2.5)), hi=float(np.percentile(diffs, 97.5)))
        log(f"[structure] basis: {json.dumps(res['basis'])}")

    # (f) relation offsets: consistency of head -> tail offsets per relation, per layer; by basis
    rid = {r["id"]: i for i, r in enumerate(rows)}
    rels = sorted({r["relation"] for r in rows if r["type"] == "relation"})
    for m in ms:
        per = {}
        for rel in rels:
            hs = [rid[r["id"]] for r in rows if r["type"] == "relation" and r["relation"] == rel]
            ts = [rid[r["id"] + ":tail"] for r in rows if r["type"] == "relation" and r["relation"] == rel]
            per[rel] = [offset_consistency(H[m][lyr][hs], H[m][lyr][ts]) for lyr in range(H[m].shape[0])]
        res["offsets"][m] = per
    log("[structure] offsets: " + " ".join(f"{m}:" + ",".join(f"{r}={max(v):.2f}" for r, v in res['offsets'][m].items())
                                           for m in ms[:2]))
    dump(res, os.path.join(out_dir, "results.json"))
    dump(view, os.path.join(ROOT, "runs", "views", "layer_matrix_bank_v1.json"))
    log("[structure] done")


if __name__ == "__main__":
    main()
