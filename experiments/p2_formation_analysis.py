"""Analysis for step 4 (formation). Reads runs/p2-formation/<model>_behaviour.json and cache/p2-formation/<model>.npz.

Behaviour (twin-averaged so label priors cancel: margin sign is flipped for the 'flipped' twin's alt/prop pairing
already, so the mean over twins measures rule-driven preference for the asserted property):
  - margin by (match, set of pieces present); application index = margin(match, ERU) - margin(mismatch, ERU);
    association = margin(mismatch, ERU); both with world-bootstrap CIs.
  - order effect: full-stage margin by order.
States, per layer (h_ent = entity mention in the probe, h_last = probe's last position):
  - step change: mean cosine distance between consecutive stages, by the piece that was added (E/R/U) and
    its position, scaled by the mean distance between different worlds at the same stage;
  - order invariance at the full stage: 1 - mean within-variant distance across orders / mean between-world
    distance (1 = order does not matter, 0 = orders differ as much as worlds);
  - property decoding: logistic-regression probe for 'which property is asserted' (twin label) on full-stage
    matched states of train worlds, tested on val worlds (matched), and applied to MISMATCHED val states
    (does the state encode the property even when the rule does not apply?);
  - cross-model: Spearman correlation of RDMs over (variant x pieces-present) mean h_last states, at matched
    relative depth, between each pair of models.

    python3 -m experiments.p2_formation_analysis
"""
from __future__ import annotations

import glob
import itertools
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN = os.path.join(ROOT, "runs", "p2-formation")
CACHE = os.path.join(ROOT, "cache", "p2-formation")
FRACS = [0.0, 0.25, 0.5, 0.75, 1.0]


def cosd(a, b):
    a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)
    b = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-9)
    return 1 - (a * b).sum(-1)


def boot(vals_by_world, rng, n=2000):
    keys = list(vals_by_world)
    est = np.mean([np.mean(vals_by_world[k]) for k in keys])
    bs = [np.mean([np.mean(vals_by_world[k]) for k in rng.choice(keys, len(keys))]) for _ in range(n)]
    return float(est), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def analyse(model, worlds, orders, rng):
    B = json.load(open(os.path.join(RUN, f"{model}_behaviour.json")))
    Z = np.load(os.path.join(CACHE, f"{model}.npz"))
    jobs, He, Hl = Z["jobs"], Z["H_ent"].astype(np.float64), Z["H_last"].astype(np.float64)
    L = B["L"]
    margin = np.array(B["margin"])
    have = ["".join(sorted(orders[o][:s])) for _, o, s in jobs]
    out = dict(model=model, L=L)
    # ---- behaviour
    by = defaultdict(lambda: defaultdict(list))
    for k, (wi, oi, st) in enumerate(jobs):
        w = worlds[wi]
        by[(w["match"], have[k])][w["world"]].append(margin[k])
    out["margin"] = {f"{'match' if m else 'mismatch'}|{h or '-'}": boot(v, rng) for (m, h), v in by.items()}
    app = {}
    for wid in by[(True, "ERU")]:
        if wid in by[(False, "ERU")]:
            app[wid] = [np.mean(by[(True, "ERU")][wid]) - np.mean(by[(False, "ERU")][wid])]
    out["application_index"] = boot(app, rng)
    out["association"] = boot(by[(False, "ERU")], rng)
    ordm = defaultdict(lambda: defaultdict(list))
    for k, (wi, oi, st) in enumerate(jobs):
        if st == 3:
            ordm[(worlds[wi]["match"], orders[oi])][worlds[wi]["world"]].append(margin[k])
    out["order_margin"] = {f"{'match' if m else 'mismatch'}|{o}": boot(v, rng) for (m, o), v in ordm.items()}
    # ---- states
    idx = {(int(wi), int(oi), int(st)): k for k, (wi, oi, st) in enumerate(jobs)}
    layers = sorted(set(min(int(round(f * L)), L) for f in FRACS))
    out["layers"] = layers
    vids = sorted(set(int(wi) for wi, _, _ in jobs))
    step = {}
    inv = {}
    for name, H in (("ent", He), ("last", Hl)):
        for l in layers:
            if name == "last" and l == 0:
                continue  # layer 0 at the last position is the same token embedding for every world: no scale
            # scale: distance between different worlds at the full stage, same order
            full = np.array([H[idx[(v, 0, 3)], l] for v in vids])
            scale = np.mean(cosd(full[:, None], full[None, :])[np.triu_indices(len(vids), 1)])
            acc = defaultdict(list)
            for v in vids:
                for oi, order in enumerate(orders):
                    for st in range(1, 4):
                        prev = idx[(v, 0, 0)] if st == 1 else idx[(v, oi, st - 1)]
                        d = cosd(H[idx[(v, oi, st)], l], H[prev, l]) / scale
                        acc[f"{order[st - 1]}@{st}"].append(d)
                        acc[order[st - 1]].append(d)
            step[f"{name}|{l}"] = {k: float(np.mean(x)) for k, x in acc.items()}
            within = np.mean([np.mean(cosd(np.array([H[idx[(v, oi, 3)], l] for oi in range(6)])[:, None],
                                           np.array([H[idx[(v, oi, 3)], l] for oi in range(6)])[None, :])[np.triu_indices(6, 1)])
                              for v in vids])
            inv[f"{name}|{l}"] = float(1 - within / scale)
    out["step_change"] = step
    out["order_invariance"] = inv
    # ---- property decoding (train worlds -> val worlds), full stage, all orders
    probe = {}
    for name, H in (("ent", He), ("last", Hl)):
        for l in layers:
            if l == 0:
                continue
            X = defaultdict(list); y = defaultdict(list)
            for k, (wi, oi, st) in enumerate(jobs):
                if st != 3:
                    continue
                w = worlds[wi]
                part = (w["split"], w["match"])
                X[part].append(H[k, l]); y[part].append(int(w["flipped"]))
            if not X.get(("train", True)) or not X.get(("val", True)):
                continue
            mu = np.mean(X[("train", True)], 0); sd = np.std(X[("train", True)], 0) + 1e-6
            clf = LogisticRegression(C=0.1, max_iter=2000).fit((np.array(X[("train", True)]) - mu) / sd, y[("train", True)])
            acc_m = clf.score((np.array(X[("val", True)]) - mu) / sd, y[("val", True)])
            acc_mm = clf.score((np.array(X[("val", False)]) - mu) / sd, y[("val", False)]) if X.get(("val", False)) else None
            probe[f"{name}|{l}"] = dict(val_match=float(acc_m), val_mismatch=acc_mm)
    out["property_probe"] = probe
    # ---- RDM for cross-model comparison: mean h_last per (variant, pieces-present), at FRACS
    cells = sorted(set((bool(worlds[wi]["match"]), bool(worlds[wi]["flipped"]), have[k]) for k, (wi, _, _) in enumerate(jobs)))
    rdm = {}
    for f in FRACS:
        l = min(int(round(f * L)), L)
        M = []
        for c in cells:
            ks = [k for k, (wi, _, _) in enumerate(jobs)
                  if (bool(worlds[wi]["match"]), bool(worlds[wi]["flipped"]), have[k]) == c]
            M.append(Hl[ks, l].mean(0))
        M = np.array(M)
        rdm[f] = cosd(M[:, None], M[None, :])[np.triu_indices(len(cells), 1)]
    return out, rdm


def main():
    W = json.load(open(os.path.join(RUN, "worlds.json")))
    worlds, orders = W["worlds"], W["orders"]
    rng = np.random.default_rng(0)
    res, rdms = {}, {}
    for p in sorted(glob.glob(os.path.join(RUN, "*_behaviour.json"))):
        m = os.path.basename(p)[: -len("_behaviour.json")]
        if not os.path.exists(os.path.join(CACHE, f"{m}.npz")):
            continue
        res[m], rdms[m] = analyse(m, worlds, orders, rng)
        r = res[m]
        print(f"\n== {m}: application index {r['application_index'][0]:+.2f} [{r['application_index'][1]:+.2f},{r['application_index'][2]:+.2f}]"
              f"  association (mismatch, all pieces) {r['association'][0]:+.2f}")
        for k in sorted(r["margin"]):
            print(f"   margin {k:16s} {r['margin'][k][0]:+.2f}")
        for k in sorted(r["order_invariance"]):
            print(f"   order-invariance {k:8s} {r['order_invariance'][k]:.2f}   step E/R/U "
                  + " ".join(f"{p}={r['step_change'][k].get(p, float('nan')):.2f}" for p in "ERU")
                  + (f"   probe match/mismatch {r['property_probe'][k]['val_match']:.2f}/{r['property_probe'][k]['val_mismatch']:.2f}" if k in r["property_probe"] else ""))
    cross = {}
    for a, b in itertools.combinations(sorted(rdms), 2):
        cross[f"{a}|{b}"] = {str(f): float(spearmanr(rdms[a][f], rdms[b][f])[0]) for f in FRACS}
    print("\ncross-model RDM Spearman (h_last; by relative depth):")
    for k, v in cross.items():
        print(f"   {k:30s} " + " ".join(f"{f}:{x:+.2f}" for f, x in v.items()))
    json.dump(dict(models=res, cross_model_rdm=cross), open(os.path.join(RUN, "analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    import sys
    if "--debug" in sys.argv:
        RUN, CACHE = RUN + "-debug", CACHE + "-debug"
    main()
