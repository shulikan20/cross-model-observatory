"""XS-1 (D-051, R1 candidate a'): is the size criterion functionally shared across model families?

First cross-model test of the size (max/min) rule code. Within each family that code is causally used (H-073
necessity, H-071 consistency, H-081 irreducibility). Here A's code is mapped into B and must act as B's size
criterion.

Code (donor A, layer l_A): mean clean - flipped difference over maxmin train twins at the query positions (positions
after the rule text through the answer prefix, aligned from the END; modal count). Rule-level, not item-level.

Map A -> B, fit WITHOUT size labels: whole-state ridge on query-position states (clean and flipped twins pooled) of
NON-size rules (plusk, plus2, times1, classify1/*), items matched across tokenizers by text and equal query count.
Fairness (identical for every donor): PCA of A-states to k dims (fit on the fit set), ridge lambda by 5-fold CV on the
fit set over a fixed grid, B layer fixed (cfg frac_b), A layer selected per donor on val (D-048).
Transferred code: delta_B = code_A @ P_k @ W (the map's linear part), norm-matched to B's own code at the same
positions, added at B's flipped twin (last k positions) with dose alpha. E = (M - Mf) / (Mc - Mf).

Conditions per recipient B: own (B's code), sham, rand (3 norm-matched random directions), for each donor A: mapped
maxmin code ('code'), mapped opswap code ('other', a rule code of a different computation through the same map), and
for trained donors a shuffled-pairing map ('shuf'). Targets: maxmin (same task) and mm2 (two-digit operands:
counterfactual consistency, the code is from single-digit maxmin twins).
Donor information: AUC of clean vs flipped val twins projected on A's code direction (held-out twins).
Token-identity floors are structurally zero here: clean and flipped twins have identical tokens at the query
positions, so an embedding-only donor's code is exactly 0 (recorded as a check).

    python3 -m experiments.p2_xs1 --config configs/p2_xs1_val.yaml
"""
import argparse, json, os, time
from collections import Counter

import numpy as np
import torch
import yaml

from experiments.p2_rule_locus import last_logprobs, replace_states
from experiments.p2_stitch import all_states, build_pairs, layer_for
from lab import models
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
qpos = lambda p: list(range(len(p["ic"]) - len(p["after"]) + len(p["rest"]), len(p["ic"])))  # noqa: E731
LAMS = [0.001, 0.01, 0.1, 1.0, 10.0]


def pcfg(cfg, split, rules, n):
    return dict(cfg, splits=[split], rules=rules, max_pairs_per_rule=n)


def fresh_pairs(c, tok):
    """2026-12-16 (H-093 fresh test): eval twins from other item seeds whose item string never occurs under seed 0
    (any split); de-duplicated across seeds, capped per rule as usual."""
    seen = {p["item"] for p in build_pairs(dict(c, seed=0, splits=["train", "val", "test"], max_pairs_per_rule=10**6), tok)}
    out, k = [], Counter()
    for s in c["fresh_seeds"]:
        for p in build_pairs(dict(c, seed=s, max_pairs_per_rule=10**6), tok):
            if p["item"] in seen or k[p["key"]] >= c["max_pairs_per_rule"]:
                continue
            seen.add(p["item"]); out.append(p); k[p["key"]] += 1
    return out


def extract(cfg, m, cache):
    """Query-position states (float32) at all candidate layers for fit / code / eval twins. Cached per model."""
    path = os.path.join(cache, m.replace(":", "_") + f".{cfg['eval_split']}.npz")
    if os.path.exists(path):
        return dict(np.load(path, allow_pickle=True))["d"].item()
    model, tok = models.load(m); L = models.n_layers(model)
    la = sorted({layer_for(L, f) for f in cfg["fracs_a"]} | {layer_for(L, cfg["frac_b"])})
    out = dict(L=L, layers=la)
    sets = dict(fit=pcfg(cfg, "train", cfg["fit_rules"], cfg["max_fit_pairs"]),
                code=pcfg(cfg, "train", [cfg.get("code_rule", "operator/maxmin"), cfg.get("other_rule", "operator/opswap")],
                          cfg["max_code_pairs"]),
                ev=pcfg(cfg, cfg["eval_split"], [f"operator/{t}" for t in cfg["targets"]], cfg["max_eval_pairs"]))
    for nm, c in sets.items():
        ps = fresh_pairs(c, tok) if (nm == "ev" and cfg.get("fresh_seeds")) else build_pairs(c, tok)
        Sc = all_states(model, tok, [p["ic"] for p in ps], la)
        Sf = all_states(model, tok, [p["if_"] for p in ps], la)
        out[nm] = [dict(item=p["item"], key=p["key"], ic=p["ic"], if_=p["if_"], a_c=p["a_c"], a_f=p["a_f"], q=qpos(p),
                        c={l: Sc[i][l][qpos(p)].astype(np.float16) for l in la},
                        f={l: Sf[i][l][qpos(p)].astype(np.float16) for l in la})
                   for i, p in enumerate(ps)]
    np.savez(path, d=np.array(out, dtype=object))
    del model
    return out


def code_of(X, key, l):
    ps = [p for p in X["code"] if p["key"] == key]
    n = Counter(len(p["q"]) for p in ps).most_common(1)[0][0]
    return np.mean([(p["c"][l].astype(np.float64) - p["f"][l]) for p in ps if len(p["q"]) == n], axis=0).astype(np.float64)


def fit_map(XA, XB, la, lb, k, rng, shuffle=False):
    """Matched fit items (same text, same query count); rows aligned from the end. PCA k on A; ridge lambda by CV."""
    B = {p["item"]: p for p in XB["fit"]}
    rows_a, rows_b = [], []
    for p in XA["fit"]:
        q = B.get(p["item"])
        if q is None or len(q["q"]) != len(p["q"]):
            continue
        for s in ("c", "f"):
            rows_a.append(p[s][la]); rows_b.append(q[s][lb])
    A = np.concatenate(rows_a).astype(np.float64); Y = np.concatenate(rows_b).astype(np.float64)
    if shuffle:
        A = A[rng.permutation(len(A))]
    mA, mY = A.mean(0), Y.mean(0)
    U, S, Vt = np.linalg.svd(A - mA, full_matrices=False)
    P = Vt[:k].T                                   # d_A x k
    Z = (A - mA) @ P; Yc = Y - mY
    folds = np.arange(len(Z)) % 5; rng.shuffle(folds)

    def solve(Zt, Yt, lam):
        G = Zt.T @ Zt
        return np.linalg.solve(G + lam * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), Zt.T @ Yt)
    cv = {}
    for lam in LAMS:
        err = 0.0
        for f in range(5):
            W = solve(Z[folds != f], Yc[folds != f], lam)
            err += np.sum((Z[folds == f] @ W - Yc[folds == f]) ** 2)
        cv[lam] = 1 - err / np.sum((Yc - Yc.mean(0)) ** 2)
    lam = max(cv, key=cv.get)
    W = solve(Z, Yc, lam)
    return (lambda D: D.astype(np.float64) @ P @ W), dict(n_rows=len(A), lam=lam, cv_r2=float(cv[lam]), k=k)


def auc(XA, la, code, rule="operator/maxmin"):
    u = code.ravel() / (np.linalg.norm(code) + 1e-12); n = len(code)
    pos, neg = [], []
    for p in XA["ev"]:
        if p["key"] != rule or len(p["q"]) < n:
            continue
        pos.append(p["c"][la][-n:].ravel() @ u); neg.append(p["f"][la][-n:].ravel() @ u)
    if not pos:
        return float("nan")
    pos, neg = np.array(pos), np.array(neg)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    cache = cfg["cache"]; os.makedirs(cache, exist_ok=True)
    rec = cfg["recipients"]
    X = {}
    for m in sorted(set(rec) | {d for ds in cfg["donors"].values() for d in ds}):
        t0 = time.time(); X[m] = extract(cfg, m, cache)
        log(f"[xs1] states {m}: fit {len(X[m]['fit'])} code {len(X[m]['code'])} ev {len(X[m]['ev'])} ({time.time() - t0:.0f}s)")
    for B in rec:
        path = os.path.join(run, f"B_{B}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(B); dev = next(model.parameters()).device
        lb = layer_for(X[B]["L"], cfg["frac_b"])
        rng = np.random.default_rng(cfg["seed"])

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

        CODE, OTHER = cfg.get("code_rule", "operator/maxmin"), cfg.get("other_rule", "operator/opswap")  # XS-2 generalisation
        own = code_of(X[B], CODE, lb)
        # 2026-12-17 (E4, donor-free susceptibility; off unless cfg susc): directions drawn from B's own state
        # distribution (difference of two of B's fit states at the same query offsets) and B's own other-rule code.
        # Separate rng, so every pre-registered condition is unchanged.
        srng = np.random.default_rng(cfg["seed"] + 17)
        own_other = code_of(X[B], OTHER, lb) if cfg.get("susc") else None
        # transferred codes per donor and donor layer (val: all candidate layers; test: the val-selected layer)
        tv, info = {}, {}
        for A in cfg["donors"][B]:
            las = [layer_for(X[A]["L"], f) for f in cfg["fracs_a"]] if cfg["eval_split"] == "val" else \
                  [layer_for(X[A]["L"], cfg["selected"][B][A])]
            for la in las:
                M, mi = fit_map(X[A], X[B], la, lb, cfg["pca_k"], np.random.default_rng(cfg["seed"]))
                cA = code_of(X[A], CODE, la); oA = code_of(X[A], OTHER, la)
                tv[(A, la, "code")] = M(cA); tv[(A, la, "other")] = M(oA)
                if cfg.get("shuffle") and not A.startswith(("rand", "emb:")):
                    Ms, _ = fit_map(X[A], X[B], la, lb, cfg["pca_k"], np.random.default_rng(cfg["seed"]), shuffle=True)
                    tv[(A, la, "shuf")] = Ms(cA)
                info[f"{A}|{la}"] = dict(mi, auc=auc(X[A], la, cA, CODE), code_norm=float(np.linalg.norm(cA)),
                                         cos_own=float((M(cA)[-min(len(own), len(cA)):].ravel() @ own[-min(len(own), len(cA)):].ravel())
                                                       / (np.linalg.norm(M(cA)[-min(len(own), len(cA)):]) * np.linalg.norm(own[-min(len(own), len(cA)):]) + 1e-12)))
        log(f"[xs1] B={B}: {len(tv)} transferred vectors ({time.time() - t0:.0f}s)")
        rows = []
        for p in X[B]["ev"]:
            T = p["key"].split("/")[1]
            pr = (p["a_c"], p["a_f"])
            Mc, Mf = margin(p["ic"], pr), margin(p["if_"], pr)
            row = dict(target=T, item=p["item"], Mc=Mc, Mf=Mf, used=Mc - Mf >= cfg["min_gap"])
            if not row["used"]:
                rows.append(row); continue
            k = min(len(p["q"]), len(own))
            Q = p["q"][-k:]
            fb = p["f"][lb][-k:].astype(np.float64)
            tn = np.linalg.norm(own[-k:])
            E = lambda M_: (M_ - Mf) / (Mc - Mf)  # noqa: E731
            vecs = {"own": own[-k:]}
            for j in range(cfg["n_rand"]):
                u = rng.standard_normal(own[-k:].shape)
                vecs[f"rand{j}"] = u
            if cfg.get("susc"):
                fitk = [q for q in X[B]["fit"] if len(q["q"]) >= k]
                for j in range(cfg.get("n_srand", 3) if len(fitk) >= 2 else 0):
                    i1, i2 = srng.choice(len(fitk), 2, replace=False)
                    vecs[f"srand{j}"] = fitk[i1]["c"][lb][-k:].astype(np.float64) - fitk[i2]["c"][lb][-k:]
                kk = min(k, len(own_other)); vecs["ownother"] = own_other[-kk:]
            for (A, la, kind), v in tv.items():
                vecs[f"{kind}:{A}|{la}"] = v[-min(k, len(v)):]
            row["sham"] = E(margin(p["if_"], pr, Q, fb))
            for nm, v in vecs.items():
                # 2026-12-16 fix (after val; SmolLM splits the rule symbol, so donors' codes can have fewer query
                # positions than B): apply each vector at B's last len(v) positions, norm-matched to B's own code there.
                kv = len(v)
                v = v * (np.linalg.norm(own[-kv:]) / (np.linalg.norm(v) + 1e-12))
                for al in cfg["alphas"]:
                    row[f"{nm}|{al:g}"] = E(margin(p["if_"], pr, Q, fb + al * np.vstack([np.zeros((k - kv, v.shape[1])), v])))
            rows.append(row)
        dump(dict(B=B, layer_b=lb, rows=rows, info=info), path)
        log(f"[xs1] B={B} done: {sum(r['used'] for r in rows)} used rows ({time.time() - t0:.0f}s)")
        del model
    log("[xs1] done")


if __name__ == "__main__":
    main()
