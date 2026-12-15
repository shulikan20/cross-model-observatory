"""DP-1: shared/specific decomposition pilot (cache only; FINDINGS pre-registration "DP-1").

Shared part of model m = ridge prediction of m's k-PC subject state from the OTHER models' k-PC states
(fit on train subjects; leave-one-model-out, so m never predicts itself). Residual = state - shared part.

Part A (relevance, CounterFact native cache, 4 LMs): idiosyncratic recall y_m = recall_m - mean_{n != m} recall_n
per subject. Test R^2 of ridge predictions of y_m from: own residual, other models' residuals, own shared part, own
layer-0 residual (embedding/tokeniser floor). Alphas chosen on val; test read once.
Part B (reliability, concept bank, 4 carrier sentences): residuals computed separately from carriers {0,1} and {2,3}
(5-fold over concepts); split-half Spearman of residual RDMs; same for the shared part and for a random-init model
(rand_qwen1.5b) treated as a fifth model whose shared part comes from the four trained ones.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

from experiments.p2_stitch import layer_for
from lab.extract import load_cache

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS = ["qwen1.5b", "qwen3b", "smollm1.7b", "olmo1b"]
FRACS = [0.25, 0.5, 0.75]
K = 64
ALPHAS = [1e-2, 1e-1, 1, 10, 100, 1000]
DRY = "--dry" in sys.argv


def pcs(X, tr, k):
    mu = X[tr].mean(0)
    _, _, Vt = np.linalg.svd(X[tr] - mu, full_matrices=False)
    Z = (X - mu) @ Vt[:k].T
    return Z / np.sqrt((Z[tr] ** 2).sum(1).mean())


def ridge(X, Y, a):
    mx, my = X.mean(0), Y.mean(0)
    Xc = X - mx
    W = np.linalg.solve(Xc.T @ Xc + a * np.eye(X.shape[1]), Xc.T @ (Y - my))
    return lambda Z: (Z - mx) @ W + my


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def decompose(Zs, tr, va):
    """Zs: list of [n, k]. Returns shared, residual lists; ridge alpha per model chosen on val."""
    sh, rs = [], []
    for m in range(len(Zs)):
        X = np.hstack([Zs[n] for n in range(len(Zs)) if n != m])
        best = max(ALPHAS, key=lambda a: r2(Zs[m][va].ravel(), ridge(X[tr], Zs[m][tr], a)(X[va]).ravel()))
        S = ridge(X[tr], Zs[m][tr], best)(X)
        sh.append(S); rs.append(Zs[m] - S)
    return sh, rs


def predict(X, y, tr, va, te):
    best = max(ALPHAS, key=lambda a: r2(y[va], ridge(X[tr], y[tr, None], a)(X[va])[:, 0]))
    return ridge(X[tr], y[tr, None], best)(X[te])[:, 0]


def part_a(rng):
    facts = [json.loads(l) for l in open(os.path.join(ROOT, "data", "facts_v2.jsonl"))]
    first, rec = {}, {}
    metas = {}
    for m in MODELS:
        metas[m] = json.load(open(os.path.join(ROOT, "cache", "3a4d0ea506bf_native", m, "meta.json")))
    for i, f in enumerate(facts):
        s = f["subject"]
        if s not in first or (f["template"].startswith("{}") and not facts[first[s]]["template"].startswith("{}")):
            first[s] = i
        rec.setdefault(s, []).append(i)
    subs = sorted(first)
    idx = np.array([first[s] for s in subs])
    split = np.array([facts[i]["split"] for i in idx])
    R = {m: np.array([np.mean([metas[m]["recall"][i] for i in rec[s]]) for s in subs]) for m in MODELS}
    out = {}
    states = {}
    for m in MODELS:
        L = metas[m]["n_layers"]
        lays = [0] + [layer_for(L, f) for f in FRACS]
        arr, _ = load_cache(os.path.join(ROOT, "cache", "3a4d0ea506bf_native", m), "subj", lays)
        states[m] = {b: arr[j][idx].astype(np.float64) for j, b in enumerate(["emb"] + FRACS)}
    # outlier filter (D-012b/D-014): drop subjects whose norm exceeds 5x median in any model at any band
    keep = np.ones(len(subs), bool)
    for m in MODELS:
        for b, X in states[m].items():
            nrm = np.linalg.norm(X, axis=1)
            keep &= nrm <= 5 * np.median(nrm)
    tr, va, te = [np.where(keep & (split == s))[0] for s in ("train", "val", "test")]
    if DRY:  # code-path check without touching test: val plays test, a slice of train plays val
        te, va, tr = va, tr[: len(tr) // 5], tr[len(tr) // 5:]
    out["n"] = dict(train=len(tr), val=len(va), test=len(te), dropped=int((~keep).sum()))
    Y = {m: R[m] - np.mean([R[n] for n in MODELS if n != m], 0) for m in MODELS}
    emb_res = decompose([pcs(states[m]["emb"], tr, K) for m in MODELS], tr, va)[1]
    for b in FRACS:
        Zs = [pcs(states[m][b], tr, K) for m in MODELS]
        sh, rs = decompose(Zs, tr, va)
        # decomposition stability: refit on two disjoint halves of train, correlate test residuals
        h = rng.permutation(tr); h1, h2 = h[: len(h) // 2], h[len(h) // 2:]
        r1, r2_ = decompose(Zs, h1, va)[1], decompose(Zs, h2, va)[1]
        res = {}
        for i, m in enumerate(MODELS):
            y = Y[m]
            P = {"own_res": predict(rs[i], y, tr, va, te), "own_shared": predict(sh[i], y, tr, va, te),
                 "emb_res": predict(emb_res[i], y, tr, va, te)}
            for j, n in enumerate(MODELS):
                if n != m:
                    P[f"res_{n}"] = predict(rs[j], y, tr, va, te)
            sc = {k: r2(y[te], p) for k, p in P.items()}
            sc["other_res_mean"] = float(np.mean([sc[f"res_{n}"] for n in MODELS if n != m]))
            # bootstrap over test subjects: own_res - other_res_mean, own_res - emb_res
            B1, B2 = [], []
            for _ in range(1000):
                s_ = rng.integers(0, len(te), len(te))
                yy = y[te][s_]
                o = r2(yy, P["own_res"][s_])
                B1.append(o - np.mean([r2(yy, P[f"res_{n}"][s_]) for n in MODELS if n != m]))
                B2.append(o - r2(yy, P["emb_res"][s_]))
            sc["d_other_ci"] = [float(np.percentile(B1, 2.5)), float(np.percentile(B1, 97.5))]
            sc["d_emb_ci"] = [float(np.percentile(B2, 2.5)), float(np.percentile(B2, 97.5))]
            sc["stability"] = float(np.mean([np.corrcoef(r1[i][te][:, d], r2_[i][te][:, d])[0, 1] for d in range(K)]))
            sc["res_var_frac"] = float((rs[i][tr] ** 2).sum() / (Zs[i][tr] ** 2).sum())
            res[m] = sc
        out[str(b)] = res
    return out


def rdm(X):
    from scipy.spatial.distance import pdist
    return pdist(X, "correlation")


def part_b(rng):
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "stimuli", "bank_v1.jsonl"))]
    conc = sorted({r["concept"] for r in rows if r["type"] == "concept"})
    pos = {(r["concept"], r["template"]): i for i, r in enumerate(rows) if r["type"] in ("concept", "paraphrase")}
    conc = [c for c in conc if all((c, t) in pos for t in range(4))]
    allm = MODELS + ["rand_qwen1.5b"]
    out = dict(n_concepts=len(conc))
    halves = {}
    for m in allm:
        d = os.path.join(ROOT, "cache", "bank_v1_829b4d0eeb", m)
        L = json.load(open(os.path.join(d, "meta.json")))["n_layers"]
        arr, _ = load_cache(d, "subj", [layer_for(L, f) for f in FRACS])
        halves[m] = {b: [np.mean([arr[j][[pos[(c, t)] for c in conc]] for t in ts], 0).astype(np.float64)
                         for ts in ((0, 1), (2, 3))] for j, b in enumerate(FRACS)}
    k = 20
    folds = np.array_split(rng.permutation(len(conc)), 5)
    for b in FRACS:
        res_h, sh_h = [], []
        for h in range(2):
            Zs = {m: None for m in allm}
            R = {m: np.zeros((len(conc), k)) for m in allm}; S = {m: np.zeros((len(conc), k)) for m in allm}
            for f in folds:
                trn = np.setdiff1d(np.arange(len(conc)), f)
                va = trn[: len(trn) // 5]; tr = trn[len(trn) // 5:]
                Z = {m: pcs(halves[m][b][h], trn, k) for m in allm}
                for m in allm:
                    others = [n for n in MODELS if n != m]
                    X = np.hstack([Z[n] for n in others])
                    a = max(ALPHAS, key=lambda a: r2(Z[m][va].ravel(), ridge(X[tr], Z[m][tr], a)(X[va]).ravel()))
                    P = ridge(X[trn], Z[m][trn], a)(X)
                    S[m][f] = P[f]; R[m][f] = Z[m][f] - P[f]
            res_h.append(R); sh_h.append(S)
        out[str(b)] = {m: dict(res_rel=float(spearmanr(rdm(res_h[0][m]), rdm(res_h[1][m]))[0]),
                               shared_rel=float(spearmanr(rdm(sh_h[0][m]), rdm(sh_h[1][m]))[0]))
                       for m in allm}
    return out


def main():
    args = [a for a in sys.argv[1:] if a != "--dry"]
    run = os.path.join(ROOT, "runs", (args[0] if args else "p2-decomp") + ("-dry" if DRY else ""))
    os.makedirs(run, exist_ok=True)
    rng = np.random.default_rng(0)
    out = dict(part_b=part_b(rng))
    print(json.dumps(out["part_b"], indent=1))
    out["part_a"] = part_a(rng)
    json.dump(out, open(os.path.join(run, "results.json"), "w"), indent=1)
    lines = [f"DP-1 part A n={out['part_a']['n']}"]
    for b in FRACS:
        for m, s in out["part_a"][str(b)].items():
            lines.append(f"  {b} {m:11s} own_res {s['own_res']:+.3f} other_res {s['other_res_mean']:+.3f} emb_res {s['emb_res']:+.3f}"
                         f" own_shared {s['own_shared']:+.3f} d_other_ci {s['d_other_ci'][0]:+.3f},{s['d_other_ci'][1]:+.3f}"
                         f" d_emb_ci {s['d_emb_ci'][0]:+.3f},{s['d_emb_ci'][1]:+.3f} stab {s['stability']:.2f} resvar {s['res_var_frac']:.2f}")
    lines.append(f"DP-1 part B n_concepts={out['part_b']['n_concepts']}")
    for b in FRACS:
        for m, s in out["part_b"][str(b)].items():
            lines.append(f"  {b} {m:14s} res_rel {s['res_rel']:+.2f} shared_rel {s['shared_rel']:+.2f}")
    open(os.path.join(run, "score.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
