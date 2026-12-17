"""E1 (FINDINGS 2026-12-17): H-025 with leave-one-answer-pair-out task maps (task_lopo) and a matched-size control
(task_m1: one *other* pair removed, 25% of rows). Copy of p2_integration_latent.py; added code is marked E1.

Original docstring: Phase 2, step 5b: competition through a LATENT channel. Exploratory; expectations FINDINGS 2026-12-13 ~02:05 UTC.

Same worlds and twins as p2_integration (formation worlds, matched, ERU). B is run on its own world wQ; at layer lB, its
residual state at the final position (the position that predicts the property) is replaced by
    h_B(Q) + alpha * (M_{A->B}(h_A(P)) - h_B(Q))
where h_A(P) is A's state at its own final position on world wP, at layer lA (same relative depth f).
M_{A->B}: ridge map (centred; lambda = 0.1 * trace(X^T X) / d_A) fit on the stimulus-bank 'last' states of A and B
(1,196 rows; rows with norm > 5x median in either model dropped). For A = B the map is the identity ("self").
Controls: shuffled (A's state from another world whose property is neither P nor Q, same map), noise (h_B(Q) + norm-matched Gaussian noise, the norm
of the alpha=1 change). E = (M - M_ownQ) / (M_ownP - M_ownQ) as in p2_integration.
Option maps: [bank, task]: 'task' maps are fit on the formation run's final-position states (all stages/orders) of the
worlds in map_splits (train); evaluate on other splits only. Self is always the identity.
Fidelity: cos(M_{A->B}(h_A(P)) - mean, h_B(P) - mean) — how well the mapped state matches B's own state for P.

    python3 -m experiments.p2_integration_latent --config configs/p2_integration_latent.yaml
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import yaml

from experiments.p2_bank_extract import cache_dir
from experiments.p2_rule_locus import answer_split, last_logprobs, replace_states
from lab import models
from lab.data.worlds import make_worlds, prefix
from lab.extract import load_cache
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def world_pairs(cfg):
    W = [w for w in make_worlds(cfg["n_worlds"], cfg["seed"]) if w["split"] in cfg["splits"] and w["match"]]
    tw = {}
    for w in W:
        tw.setdefault(w["world"], {})[w["flipped"]] = w
    pairs = [(t[False], t[True]) for t in tw.values() if len(t) == 2]
    return pairs + [(q, p) for p, q in pairs]


def prompt_ids(tok, w, text_world):
    pre_ans, a, b = answer_split(tok, w["prop"], w["alt"])
    return models.encode(tok, prefix(text_world, "ERU", 3) + w["probe_prop"]) + pre_ans, a, b


@torch.no_grad()
def final_states(name, pairs, fracs):
    """h(P) and h(Q) at the final position, at layers round(f*L), for every pair; float64."""
    model, tok = models.load(name); dev = next(model.parameters()).device
    L = models.n_layers(model)
    layers = [int(round(f * L)) for f in fracs]
    out = {"L": L, "layers": layers, "P": [], "Q": []}
    for wP, wQ in pairs:
        for key, tw in (("P", wP), ("Q", wQ)):
            ids, _, _ = prompt_ids(tok, wP, tw)
            hs = model(torch.tensor([ids], device=dev), output_hidden_states=True).hidden_states
            out[key].append(np.stack([hs[l][0, -1].double().cpu().numpy() for l in layers]))
    out["P"], out["Q"] = np.array(out["P"]), np.array(out["Q"])
    del model
    return out


_TASK = {}


def pkey(w):  # E1: unordered answer pair
    return "|".join(sorted([w["prop"], w["alt"]]))


def task_states(m, cfg, exclude=None):
    """Final-position states of the formation run (all stages and orders) for worlds in cfg['map_splits'];
    E1: rows of worlds whose answer pair is in `exclude` are dropped."""
    if m not in _TASK:
        _TASK.clear() if len(_TASK) > 2 else None
        W = json.load(open(os.path.join(ROOT, cfg["map_worlds"])))["worlds"]
        z = np.load(os.path.join(ROOT, cfg["map_cache"], f"{m.replace(':', '_')}.npz"))
        keep = np.array([W[j]["split"] in cfg["map_splits"] for j in z["jobs"][:, 0]])
        _TASK[m] = (z["H_last"][keep], np.array([pkey(W[j]) for j in z["jobs"][keep, 0]]))
    H, keys = _TASK[m]
    return H if not exclude else H[~np.isin(keys, list(exclude))]


def fit_map(A, B, la, lb, kind="bank", cfg=None, exclude=None):
    if kind == "bank":
        XA, _ = load_cache(cache_dir(A), "last"); XB, _ = load_cache(cache_dir(B), "last")
        X, Y = XA[la].astype(np.float64), XB[lb].astype(np.float64)
    else:  # task: same-format prompts from the fit worlds
        X, Y = task_states(A, cfg, exclude)[:, la].astype(np.float64), task_states(B, cfg, exclude)[:, lb].astype(np.float64)
    na, nb = np.linalg.norm(X, axis=1), np.linalg.norm(Y, axis=1)
    ok = (na < 5 * np.median(na)) & (nb < 5 * np.median(nb))
    X, Y = X[ok], Y[ok]
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    lam = 0.1 * np.trace(Xc.T @ Xc) / Xc.shape[1]
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(Xc.shape[1]), Xc.T @ Yc)
    return lambda h: (h - mx) @ W + my, my


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_integration_latent.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    pairs = world_pairs(cfg)
    ms, fracs = cfg["models"], cfg["fracs"]
    log(f"[latent] {len(pairs)} pairs, models {ms}, fracs {fracs}")
    S = {}
    for m in ms:
        t0 = time.time(); S[m] = final_states(m, pairs, fracs); log(f"[latent] states {m} {time.time() - t0:.0f}s")
    rng = np.random.default_rng(cfg["seed"])
    # shuffled donor: another world whose property is neither P nor Q of this one (else it carries the same answer)
    shuf = []
    for wP, wQ in pairs:
        cand = [j for j, (xP, _) in enumerate(pairs) if xP["prop"] not in (wP["prop"], wP["alt"])]
        shuf.append(int(rng.choice(cand)))
    for B in cfg.get("recipients", ms):  # 2026-12-16 (D-047): random-init donors are never recipients
        p = os.path.join(run, f"B_{B}.json")
        if os.path.exists(p):
            continue
        t0 = time.time()
        model, tok = models.load(B); dev = next(model.parameters()).device
        res = {"B": B, "fracs": fracs, "rows": []}  # E1 rows also carry the answer pair
        maps = {}
        PK = sorted({pkey(wP) for wP, _ in pairs})  # E1
        m1_rows = set(np.random.default_rng(1).choice(len(pairs), size=len(pairs) // 4, replace=False).tolist())  # E1
        for A in ms:
            for fi in range(len(fracs)):
                la, lb = S[A]["layers"][fi], S[B]["layers"][fi]
                for kind in cfg.get("maps", ["bank"]):
                    if A == B and kind != "bank":
                        continue  # identity: map kind irrelevant
                    maps[(A, fi, kind)] = (lambda h: h, S[B]["P"][:, fi].mean(0)) if A == B else fit_map(A, B, la, lb, kind, cfg)
                if A != B:  # E1: one map per held-out answer pair, and a matched-size map with the next pair removed
                    for i, pk in enumerate(PK):
                        maps[(A, fi, "task_lopo", pk)] = fit_map(A, B, la, lb, "task", cfg, exclude={pk})
                        maps[(A, fi, "task_m1", pk)] = fit_map(A, B, la, lb, "task", cfg, exclude={PK[(i + 1) % len(PK)]})
        for k, (wP, wQ) in enumerate(pairs):
            idsQ, ta, tb = prompt_ids(tok, wP, wQ)
            idsP, _, _ = prompt_ids(tok, wP, wP)
            T = len(idsQ)

            def run_m(layer=None, vec=None):
                x = torch.tensor([idsQ], device=dev)
                if layer is None:
                    lp = last_logprobs(model, x)[0]
                else:
                    mask = torch.zeros(1, T, dtype=torch.bool); mask[0, -1] = True
                    new = torch.zeros(1, T, len(vec)); new[0, -1] = torch.tensor(vec, dtype=torch.float32)
                    with replace_states(model, layer, mask.to(dev), new.to(dev)):
                        lp = last_logprobs(model, x)[0]
                return float(lp[ta] - lp[tb])
            row = dict(world=wP["world"], flipped=wP["flipped"], pair=pkey(wP), own_Q=run_m(),
                       own_P=float((lambda lp: lp[ta] - lp[tb])(last_logprobs(model, torch.tensor([idsP], device=dev))[0])),
                       cells={})
            for fi in range(len(fracs)):
                lb = S[B]["layers"][fi]
                hQ = S[B]["Q"][k, fi]; hPB = S[B]["P"][k, fi]
                for key, (M, mu) in maps.items():
                    A, fj, kind = key[:3]
                    if fj != fi:
                        continue
                    if len(key) == 4:  # E1: per-pair maps apply only to rows of their pair
                        if key[3] != pkey(wP) or (kind == "task_m1" and k not in m1_rows):
                            continue
                    tgt = M(S[A]["P"][k, fi]); tgt_sh = M(S[A]["P"][shuf[k], fi])
                    fid = float(np.dot(tgt - mu, hPB - mu) / (np.linalg.norm(tgt - mu) * np.linalg.norm(hPB - mu) + 1e-9))
                    c = {"fidelity": fid}
                    for al in cfg["alphas"]:
                        c[f"a{al}"] = run_m(lb, hQ + al * (tgt - hQ))
                    c["shuffled"] = run_m(lb, hQ + (tgt_sh - hQ))
                    d = tgt - hQ
                    c["noise"] = run_m(lb, hQ + rng.standard_normal(len(d)) * np.linalg.norm(d) / np.sqrt(len(d)))
                    row["cells"][f"{A}|{fi}" + ("" if kind == "bank" else f"|{kind}")] = c
            res["rows"].append(row)
        dump(res, p)
        log(f"[latent] B={B} done in {time.time() - t0:.0f}s")
        del model
    log("[latent] done")


if __name__ == "__main__":
    main()
