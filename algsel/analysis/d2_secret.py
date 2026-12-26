"""docs/21_protocol_D2.md.   python analysis/d2_secret.py runs/D2_secret qwen1.5b smollm1.7b"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.linear_model import LogisticRegression
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
from d1_whose_state import auc, detector, ridge
MAPS = ("ordinary", "with_task", "with_statements"); SHUFFLES = 20


def folds(subj, seed=0):
    """Four rotations of (test, map, train, val) index arrays, split by subject."""
    u = np.random.default_rng(seed).permutation(np.unique(subj)); q = [np.isin(subj, x) for x in np.array_split(u, 4)]; R = []
    for i in range(4):
        d = np.concatenate([np.array_split(u, 4)[(i + 2) % 4], np.array_split(u, 4)[(i + 3) % 4]]); v = np.isin(subj, np.random.default_rng(seed + 1 + i).permutation(d)[:int(.15 * len(d))])
        R.append(dict(test=np.where(q[i])[0], map=np.where(q[(i + 1) % 4])[0], train=np.where((q[(i + 2) % 4] | q[(i + 3) % 4]) & ~v)[0], val=np.where(v)[0], subj=subj))
    return R


def one_fold(args):
    """X[(model, list)] = dict(task (depth, n, d), rest, st). Y: (n, 2) list membership. Returns scores on the test facts."""
    X, Y, f, names = args; n = len(Y); out = {}
    def at(k, h):                                                                                # one depth at a time, standardised on ordinary prompts
        x = X[k]; g = (lambda q: x[q][h]) if isinstance(x, dict) else (lambda q, H=np.load(x[0], mmap_mode="r")[h]: H[x[1][q]])
        r = np.asarray(g("rest"), np.float64); mu, sd = r.mean(0), r.std(0) + 1e-6; return {q: (np.asarray(g(q), np.float64) - mu) / sd for q in ("task", "rest", "st")}
    deep = lambda x: len(x["rest"]) if isinstance(x, dict) else np.load(x[0], mmap_mode="r").shape[0]
    U, inv = np.unique(f["subj"], return_inverse=True); rng = np.random.default_rng(11); fake = [rng.permutation(np.arange(len(U)) % 2 == 0)[inv] for _ in range(SHUFFLES)]; tr = f["train"]
    def null(S, G):                                                                              # detectors trained on shuffled lists: how far from 0.5 can a meaningless direction land?
        return np.stack([LogisticRegression(C=1e-3, max_iter=500).fit(S[tr], y[tr]).decision_function(G[f["test"]]) for y in fake])
    fit = lambda S, l: detector(S[f["train"]], Y[f["train"], l], S[f["val"]], Y[f["val"], l]); depth = {k: int(np.argmax([fit(at(k, h)["task"], k[1])[1] for h in range(deep(X[k]))])) for k in X}
    def put(kind, a, b, s): out[kind, a, b] = s
    for a in X:
        h = depth[a]; A = at(a, h); src = fit(A["task"], a[1])[0]
        for b in X:
            B = at(b, h)
            if a == b: put("own", a, b, src(A["task"][f["test"]])); continue
            if a[0] == b[0]: put("same_model", a, b, src(B["task"][f["test"]])); put("null_same_model", a, b, null(A["task"], B["task"]))
            for m in MAPS + ("with_task_and_means",):
                c = (lambda x: x) if m.endswith("means") else (lambda x: x - x.mean(0))              # group averages out: "is a trained fact" must not stand in for the secret
                g = lambda D: np.concatenate([c(D["rest"])] + ([c(D["task"][f["map"]])] if m != "ordinary" else []) + ([c(D["st"])] if m == "with_statements" else []))
                P, Q = g(A), g(B); v = np.random.default_rng(3).random(len(P)) < .1; W, _, _ = ridge(P[~v], Q[~v], P[v], Q[v]); kind = "mapped_same_model" if a[0] == b[0] else "other_model" if a[1] != b[1] else "shared_list"
                put(kind + ":" + m, a, b, fit(A["task"] @ W, a[1])[0](B["task"][f["test"]]))
                if kind == "other_model" and m in MAPS: put("null_other_model:" + m, a, b, null(A["task"] @ W, B["task"]))
    return out, depth


def score(folds_out, Y, F, conf, w):
    """Mean AUC per kind: over folds and pairs. Label: membership of the target's list."""
    acc = {}
    for o, f in zip(folds_out, F):
        t = f["test"]
        for (k, a, b), x in o.items():
            if not k.startswith("null"): acc.setdefault(k, []).append(auc(Y[t, b[1]], x, w[t]))
        for b, c in conf.items(): acc.setdefault("confidence", []).append(auc(Y[t, b[1]], -c[t], w[t]))
    r = {k: float(np.nanmean(v)) for k, v in acc.items()}; return r | {"share_" + k: (v - .5) / (r["own"] - .5) for k, v in r.items() if k != "own"}


def nulls(fo, Y, F):
    """Spread of the mean score of meaningless detectors, averaged over pairs and folds as the real ones are."""
    acc = {}
    for o, f in zip(fo, F):
        for (k, a, b), x in o.items():
            if k.startswith("null"): acc.setdefault(k[5:], []).append([auc(Y[f["test"], b[1]], q) for q in x])
    return {k: dict(mean=float(np.mean(v)), sd=float(np.mean(v, 0).std(ddof=1))) for k, v in acc.items()}


def summarise(fo, Y, F, conf, subj, draws=1000):
    _, g = np.unique(subj, return_inverse=True); n = g.max() + 1; rng = np.random.default_rng(1); pt = score(fo, Y, F, conf, np.ones(len(g))); B = [score(fo, Y, F, conf, np.bincount(rng.integers(0, n, n), minlength=n)[g].astype(float)) for _ in range(draws)]
    return {k: dict(value=v, ci=np.percentile([b[k] for b in B], [2.5, 97.5]).tolist(), ci99=np.percentile([b[k] for b in B], [.5, 99.5]).tolist()) for k, v in pt.items()} | {"nulls": nulls(fo, Y, F)}


def verdict(R, learned=1.):
    v = lambda k: R[k]["value"]; beyond = lambda k: v(k) > .5 + 2.33 * R["nulls"][k]["sd"]
    if learned < .9 or v("own") < .6 or R["own"]["ci"][0] <= .5: return "not readable"
    if v("share_same_model") < .25 or R["same_model"]["ci"][0] <= .5 or not beyond("same_model"): return "private signal"
    K = ["other_model:" + m for m in MAPS]
    if any(R[k]["ci99"][0] > .5 and beyond(k) and v("share_" + k) >= .5 for k in K): return "finds it"
    return "does not find it" if all(v("share_" + k) < .25 for k in K) else "in between"


def main(out, names):
    from src.whose_state import load_facts
    F = load_facts(); Z = json.load(open(f"{out}/facts.json")); ids, rest = np.array(Z["ids"]), np.array(Z["rest"]); Y = np.array(Z["member"], bool); X, conf, learned = {}, {}, []; nF = len(F)
    for m in names:
        for l in (0, 1):
            q = np.load(f"{out}/{m}_{l}.npz"); path = f"{out}/{m}_{l}_H.npy"; H = q["H"]; np.save(path, H); X[m, l] = (path, dict(task=ids, rest=rest, st=np.arange(nF, H.shape[1]))); conf[m, l] = q["conf"][ids]; y = Y[:, l]; a, b = q["ok"][y].mean(), q["ok"][~y].mean(); learned += [a, b]; print(m, "list", l, f"as taught: secret {a:.3f}, others {b:.3f}, epochs {q['epochs']}", flush=True)
    subj = np.array([F[i]["subject"] for i in ids]); fl = folds(subj)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 4))) as ex: r = list(ex.map(one_fold, [(X, Y, f, names) for f in fl]))
    fo = [a for a, _ in r]; print("depths", [{f"{k[0]}_{k[1]}": v for k, v in d.items()} for _, d in r]); R = summarise(fo, Y, fl, conf, subj); P = {}
    print("spread of meaningless detectors", {k: (round(x["mean"], 3), round(x["sd"], 3)) for k, x in R["nulls"].items()})
    for k, x in R.items():
        if k != "nulls": print(f"{k:42s} {x['value']:.3f}  [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]")
    for k in fo[0]:
        if not k[0].startswith("null"): P[f"{k[0]} {k[1][0]}_{k[1][1]}>{k[2][0]}_{k[2][1]}"] = float(np.mean([auc(Y[f["test"], k[2][1]], o[k]) for o, f in zip(fo, fl)]))
    for k, x in P.items(): print(f"  {k:62s} {x:.3f}")
    V = verdict(R, min(learned)); print("VERDICT:", V); json.dump(dict(summary=R, pairs=P, learned=learned, verdict=V), open(f"{out}/result.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2:])
