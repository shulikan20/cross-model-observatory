"""Block A diagnosis: is the late (answer-forming) operator state unshared, or is the map missing the part that matters?

Late-depth stitching failed (FINDINGS 2026-12-13 15:10: cross 'after' 0.04 at f 0.75 vs 0.28 at f 0.5) although the
ridge map was 0.95 accurate on whole states. A stitch only transfers the RULE if the map carries the rule-dependent
DIFFERENCE between twin prompts (clean minus flipped rule, same query). This script measures, without any patching:

  diff fidelity  dfid = cos( M(a_clean) - M(a_flip) , b_clean - b_flip ) over the query positions of each val twin
                 (flattened [n_query, d]; median over twins), and the norm ratio |M dA| / |dB|.
  state fidelity sfid = median cosine of M(a) vs b at the query positions only (the caveat of the 15:10 entry).

Maps A -> B (Qwen 0.5B / 1.5B / 3B, shared tokenizer, exact token alignment), for each tested rule key held out:
  ridge      : as p2_stitch (corpus + arith + same-format prompts, rule holdout), whole states
  ridge_rand : same, rows permuted (floor)
  diff_out   : linear map fit on DIFFERENCES at query positions of TRAIN twins of all other rules (no intercept)
  diff_in    : same, also including train twins of the tested rule (an upper bound: held-out items, same rule)
  mlp        : linear + 1-hidden-layer GELU MLP on whole states, same fit data as ridge (non-linear); late depth only
Self reference: B's own val difference vs B's own train-mean difference for the rule (how stereotyped dB is).

    python3 -m experiments.p2_late_diag --config configs/p2_late_diag.yaml
"""
import argparse
import os
import time

import numpy as np
import torch
import yaml

from experiments.p2_stitch import all_states, arith_texts, build_pairs, fit_map, layer_for
from experiments.p2_rule_transplant import corpus_texts
from lab import models
from lab.data.rules import all_items
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def fit_lin0(X, Y, lam):
    """Ridge without intercept (differences)."""
    X, Y = X.astype(np.float64), Y.astype(np.float64)
    G = X.T @ X
    W = np.linalg.solve(G + lam * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), X.T @ Y)
    return lambda Z: Z.astype(np.float64) @ W


def fit_mlp(X, Y, seed=0, epochs=40, hidden=2048, wd=1e-4, log=print):
    torch.manual_seed(seed)
    X = torch.tensor(X, dtype=torch.float32); Y = torch.tensor(Y, dtype=torch.float32)
    mx, sx = X.mean(0), X.std(0) + 1e-6; my, sy = Y.mean(0), Y.std(0) + 1e-6
    Xn, Yn = (X - mx) / sx, (Y - my) / sy
    n = len(Xn); perm = torch.randperm(n); nv = n // 10
    va, tr = perm[:nv], perm[nv:]
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.GELU(), torch.nn.Linear(hidden, Y.shape[1]))
    lin = torch.nn.Linear(X.shape[1], Y.shape[1])  # linear skip, so the MLP can only add to a linear map
    params = list(net.parameters()) + list(lin.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=wd)
    best, state = 1e9, None
    for ep in range(epochs):
        tr = tr[torch.randperm(len(tr))]
        for i in range(0, len(tr), 512):
            b = tr[i:i + 512]
            loss = ((net(Xn[b]) + lin(Xn[b]) - Yn[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            vl = float(((net(Xn[va]) + lin(Xn[va]) - Yn[va]) ** 2).mean())
        if vl < best:
            best, state = vl, ([p.detach().clone() for p in params])
    for p, s in zip(params, state):
        p.data.copy_(s)
    log(f"    mlp val mse {best:.3f}")

    @torch.no_grad()
    def f(Z):
        Z = (torch.tensor(np.asarray(Z), dtype=torch.float32) - mx) / sx
        return ((net(Z) + lin(Z)) * sy + my).double().numpy()
    return f


def cosflat(a, b):
    a, b = a.ravel(), b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_late_diag.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    ms = cfg["models"]
    tcfg = dict(cfg, splits=["train"], rules=cfg["fit_rules"], max_pairs_per_rule=cfg["max_train_pairs_per_rule"])
    S, Ls = {}, {}
    pairs = tpairs = None
    for m in ms:
        t0 = time.time()
        model, tok = models.load(m); L = models.n_layers(model); Ls[m] = L
        if pairs is None:
            pairs = build_pairs(cfg, tok); tpairs = build_pairs(tcfg, tok)
            ct = corpus_texts() + arith_texts(cfg["seed"])
            seen = set()
            for i in all_items(cfg["seed"]):
                t = i["rule_text"] + i["query"]
                if i["split"] == "train" and t not in seen:
                    seen.add(t); ct.append((t, f"{i['family']}/{i['rule']}"))
            corpus_ids = [models.encode(tok, t) for t, _ in ct]; corpus_key = [k for _, k in ct]
            log(f"[late] val twins {len(pairs)}, train twins {len(tpairs)}, corpus {len(ct)}")
        layers = sorted({layer_for(L, f) for f in cfg["fracs"]})
        S[m] = dict(corpus=all_states(model, tok, corpus_ids, layers),
                    clean=all_states(model, tok, [p["ic"] for p in pairs], layers),
                    flip=all_states(model, tok, [p["if_"] for p in pairs], layers),
                    tclean=all_states(model, tok, [p["ic"] for p in tpairs], layers),
                    tflip=all_states(model, tok, [p["if_"] for p in tpairs], layers))
        del model
        log(f"[late] states {m} {time.time() - t0:.0f}s")
    qpos = lambda p: list(range(len(p["ic"]) - len(p["after"]) + len(p["rest"]), len(p["ic"])))  # query + prefix
    rng = np.random.default_rng(cfg["seed"])
    out = []
    keys = sorted({p["key"] for p in pairs})
    for f in cfg["fracs"]:
        for B in ms:
            lb = layer_for(Ls[B], f)
            for A in ms:
                if A == B:
                    continue
                la = layer_for(Ls[A], f)
                for key in keys:
                    t0 = time.time()
                    keep = [i for i, k in enumerate(corpus_key) if k != key]
                    XA = np.concatenate([S[A]["corpus"][i][la][1:] for i in keep])
                    XB = np.concatenate([S[B]["corpus"][i][lb][1:] for i in keep])
                    na, nb = np.linalg.norm(XA, axis=1), np.linalg.norm(XB, axis=1)
                    ok = (na < 5 * np.median(na)) & (nb < 5 * np.median(nb)); XA, XB = XA[ok], XB[ok]
                    maps = {"ridge": fit_map(XA, XB, cfg["ridge"]),
                            "ridge_rand": fit_map(XA, XB, cfg["ridge"], perm=rng.permutation(len(XA)))}
                    if f in cfg.get("mlp_fracs", []):
                        maps["mlp"] = fit_mlp(XA, XB, seed=cfg["seed"], epochs=cfg["mlp_epochs"], hidden=cfg["mlp_hidden"], log=log)
                    for nm, inc in (("diff_out", False), ("diff_in", True)):
                        idx = [j for j, p in enumerate(tpairs) if inc or p["key"] != key]
                        dA = np.concatenate([(S[A]["tclean"][j][la] - S[A]["tflip"][j][la])[qpos(tpairs[j])] for j in idx])
                        dB = np.concatenate([(S[B]["tclean"][j][lb] - S[B]["tflip"][j][lb])[qpos(tpairs[j])] for j in idx])
                        maps[nm] = fit_lin0(dA, dB, cfg["ridge"])
                    # self reference: B's train-mean difference for this rule at each query offset from the end
                    tr = [j for j, p in enumerate(tpairs) if p["key"] == key]
                    for k, p in enumerate(pairs):
                        if p["key"] != key:
                            continue
                        Q = qpos(p)
                        dB = (S[B]["clean"][k][lb] - S[B]["flip"][k][lb])[Q].astype(np.float64)
                        row = dict(f=f, A=A, B=B, key=key, pair=k, nq=len(Q), dB_norm=float(np.linalg.norm(dB)))
                        for nm, M in maps.items():
                            if nm.startswith("diff"):
                                dM = M((S[A]["clean"][k][la] - S[A]["flip"][k][la])[Q])
                            else:
                                dM = M(S[A]["clean"][k][la][Q]) - M(S[A]["flip"][k][la][Q])
                                Mv, Bv = M(S[A]["clean"][k][la][Q]), S[B]["clean"][k][lb][Q].astype(np.float64)
                                row[f"sfid_{nm}"] = float(np.median((Mv * Bv).sum(1) / (np.linalg.norm(Mv, axis=1) * np.linalg.norm(Bv, axis=1) + 1e-12)))
                            row[f"dfid_{nm}"] = cosflat(dM, dB)
                            row[f"nrat_{nm}"] = float(np.linalg.norm(dM) / (np.linalg.norm(dB) + 1e-12))
                        # same-length train twins only (query offsets must align)
                        ref = [(S[B]["tclean"][j][lb] - S[B]["tflip"][j][lb])[qpos(tpairs[j])] for j in tr if len(qpos(tpairs[j])) == len(Q)]
                        row["dfid_selfmean"] = cosflat(np.mean(ref, 0), dB) if ref else None
                        out.append(row)
                    log(f"[late] f={f} {A}->{B} {key} {time.time() - t0:.0f}s")
        dump(out, os.path.join(run, "rows.json"))
    dump(out, os.path.join(run, "rows.json"))
    log("[late] done")


if __name__ == "__main__":
    main()
