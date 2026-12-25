"""docs/19_protocol_D1.md.   python analysis/d1_whose_state.py runs/D1_whose"""
import itertools, json, os, sys, warnings
import numpy as np
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
CS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1); ALPHAS = 10. ** np.arange(0, 7)


def auc(y, s, w=None):
    """AUC with integer item weights; ties count half."""
    y = np.asarray(y, bool); w = np.ones(len(y)) if w is None else w
    u, inv = np.unique(s, return_inverse=True); p = np.bincount(inv, w * y, len(u)); q = np.bincount(inv, w * ~y, len(u))
    d = p.sum() * q.sum(); return float((p * (np.cumsum(q) - q / 2)).sum() / d) if d else np.nan


def ridge(X, Y, Xv, Yv):
    """Best validation error over ALPHAS. X, Y are standardised on the map facts, so no intercept is needed."""
    e, V = np.linalg.eigh(X.T @ X); VY = V.T @ (X.T @ Y); XV = Xv @ V; best = None
    for a in ALPHAS:
        c = VY / (np.maximum(e, 0) + a)[:, None]; err = ((XV @ c - Yv) ** 2).mean()
        if best is None or err < best[0]: best = (err, V @ c, a)
    return best[1], 1 - best[0] / ((Yv - Yv.mean(0)) ** 2).mean(), best[2]


def detector(X, y, Xv, yv):
    ms = [LogisticRegression(C=c, max_iter=2000).fit(X, y) for c in CS]; v = [auc(yv, m.decision_function(Xv)) for m in ms]
    return ms[int(np.argmax(v))].decision_function, float(max(v))


def swaps(rel, k, rng):
    """k orderings of the items, each fact receiving the remainder of another fact of the same relation."""
    P = np.tile(np.arange(len(rel)), (k, 1))
    for r in np.unique(rel):
        ix = np.where(rel == r)[0]
        if len(ix) > 1:
            for p in P: o = rng.permutation(ix); p[o] = np.roll(o, 1)
    return P


def pair(ZA, ZB, yA, yB, ix, rel, text=None, seed=0, k=20):
    """Scores on test facts for one directed pair. ZA, ZB: states at the chosen depth. ix: index arrays map, det, val, test."""
    m, d, v, t = (ix[s] for s in ("map", "det", "val", "test")); z = lambda Z: (Z - Z[m].mean(0)) / (Z[m].std(0) + 1e-6)
    A, B = z(ZA), z(ZB); M, r2, _ = ridge(A[m], B[m], A[v], B[v]); P = A @ M; N, r2b, _ = ridge(B[m], A[m], B[v], A[v])
    moved, _ = detector(P[d], yA[d], P[v], yA[v]); own, _ = detector(B[d], yB[d], B[v], yB[v]); shared, _ = detector(P[d], yB[d], P[v], yB[v]); src, _ = detector(A[d], yA[d], A[v], yA[v])
    R = B[t] - P[t]; S = [P[t] + R[p] for p in swaps(rel[t], k, np.random.default_rng(seed))]
    out = dict(moved=moved(B[t]), own=own(B[t]), shared=shared(P[t]), moved_predicted=moved(P[t]), source=src(A[t]), reverse=src(B[t] @ N))
    out["moved_swap"] = np.stack([moved(x) for x in S]); out["own_swap"] = np.stack([own(x) for x in S]); out["reverse_swap"] = np.stack([src(x @ N) for x in S])
    if text is not None:
        T = np.array(text, object); X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2); a = X.fit_transform(T[d]); out["words"] = detector(a, yA[d], X.transform(T[v]), yA[v])[0](X.transform(T[t]))
        out["words_b"] = detector(a, yB[d], X.transform(T[v]), yB[v])[0](X.transform(T[t]))         # text only, with B's labels
        out["relation"] = np.array([yA[d][rel[d] == r].mean() if (rel[d] == r).any() else yA[d].mean() for r in rel[t]])
    return out, dict(r2=float(r2), r2_reverse=float(r2b))


def score(y, s, w, keep):
    s = np.atleast_2d(s); return float(np.mean([auc(y[keep], x[keep], w[keep]) for x in s]))


def table(P, w):
    """Mean over pairs of every score on disagreement items ('d_') and on all test facts ('a_'). P: list of (outputs, yA_test, yB_test)."""
    ks = P[0][0].keys(); r = {"d_" + k: np.mean([score(b, o[k], w, a != b) for o, a, b in P]) for k in ks}
    r |= {"a_" + k: np.mean([score(b, o[k], w, np.ones(len(b), bool)) for o, a, b in P]) for k in ("moved", "own")}
    r |= {"s_" + k: np.mean([score(b, o[k], w, a == b) for o, a, b in P]) for k in ("moved", "own")}          # facts on which the models agree
    r["gain"] = r["d_moved"] - r["d_moved_swap"]; r["gain_own"] = r["d_own"] - r["d_own_swap"]; r["gain_reverse"] = r["d_reverse"] - r["d_reverse_swap"]
    r["premium"] = r["d_own"] - max(r.get("d_words_b", .5), .5); r["kept"] = (r["s_moved"] - .5) / (r["s_own"] - .5); r["share"] = (r["d_moved"] - .5) / (r["d_own"] - .5)
    return {k: float(x) for k, x in r.items()}


def summarise(P, subj, draws=1000):
    _, g = np.unique(subj, return_inverse=True); n = g.max() + 1; rng = np.random.default_rng(1); pt = table(P, np.ones(len(g)))
    Q = [({k: v[:5] if v.ndim == 2 else v for k, v in o.items()}, a, b) for o, a, b in P]          # five swaps are enough for the resampling
    B = [table(Q, np.bincount(rng.integers(0, n, n), minlength=n)[g].astype(float)) for _ in range(draws)]
    return {k: dict(value=pt[k], ci=np.nanpercentile([b[k] for b in B], [2.5, 97.5]).tolist()) for k in pt}


def verdict(R):
    v = lambda k: R[k]["value"]; c = lambda k: R[k]["ci"]
    if not (v("premium") >= .05 and c("premium")[0] > 0 and v("kept") >= .8): return "not readable"
    if c("d_moved")[0] > .5 and c("gain")[0] > 0 and v("share") >= .5: return "reads the target"
    if c("d_moved")[1] < .5 or v("share") < .25: return "does not read the target"
    return "in between"


def main(out):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from src.whose_state import DEPTHS, load_facts
    F = load_facts(); names = ("qwen1.5b", "qwen3b", "smollm1.7b", "olmo1b"); D = {n: np.load(f"{out}/{n}.npz") for n in names}; D = {n: dict(H=z["H"], right=z["right"], conf=z["conf"]) for n, z in D.items()}
    sp = np.array([f["split"] for f in F]); su = np.array([f["subject"] for f in F]); rel = np.array([f["relation"] for f in F]); text = [f["prompt"] for f in F]
    S = np.random.default_rng(0).permutation(np.unique(su[sp == "train"])); half = np.isin(su, S[:len(S) // 2])
    ix = dict(map=np.where((sp == "train") & half)[0], det=np.where((sp == "train") & ~half)[0], val=np.where(sp == "val")[0], test=np.where(sp == "test")[0]); t = ix["test"]
    depth = {}
    for a in names:                                                                               # A's own validation score only
        v = []
        for H in D[a]["H"]: Z = (H - H[ix["map"]].mean(0)) / (H[ix["map"]].std(0) + 1e-6); v.append(detector(Z[ix["det"]], D[a]["right"][ix["det"]], Z[ix["val"]], D[a]["right"][ix["val"]])[1])
        depth[a] = int(np.argmax(v)); print(a, "right", D[a]["right"].mean().round(3), "validation", np.round(v, 3), "depth", DEPTHS[depth[a]], flush=True)
    P, info = {}, {}
    for a, b in itertools.permutations(names, 2):
        l = depth[a]; o, q = pair(D[a]["H"][l], D[b]["H"][l], D[a]["right"], D[b]["right"], ix, rel, text); o["confidence"] = D[b]["conf"][t]; P[a, b] = (o, D[a]["right"][t], D[b]["right"][t])
        r = table([P[a, b]], np.ones(len(t))); info[f"{a}>{b}"] = q | {"n_disagree": int((P[a, b][1] != P[a, b][2]).sum())} | r; print(a, ">", b, info[f"{a}>{b}"]["n_disagree"], {k: round(r[k], 3) for k in ("d_moved", "d_moved_swap", "d_own", "d_own_swap", "d_words_b", "s_moved", "s_own")}, flush=True)
    R = summarise(list(P.values()), su[t])
    for k, x in R.items(): print(f"{k:18s} {x['value']:.3f}  [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]")
    q = lambda a, b: a.startswith("qwen") and b.startswith("qwen"); W = lambda ps: {k: round(x, 3) for k, x in table(ps, np.ones(len(t))).items() if k in ("d_moved", "d_own", "premium", "gain", "gain_own", "share", "kept")}
    print("between Qwen models", W([p for k, p in P.items() if q(*k)])); print("other pairs", W([p for k, p in P.items() if not q(*k)]))
    wr = {}                                                                                       # within relations: mean over relations with 10+ items of each kind
    for k in ("moved", "moved_swap", "own", "own_swap", "shared", "confidence", "words", "words_b"):
        z = []
        for o, a, b in P.values():
            for r in np.unique(rel[t]):
                m = (a != b) & (rel[t] == r)
                if min((b[m]).sum(), (~b[m]).sum()) >= 10: z.append(score(b, o[k], np.ones(len(b)), m))
        wr[k] = (round(float(np.mean(z)), 3), len(z))
    print("within relations", wr); print("VERDICT:", verdict(R)); json.dump(dict(summary=R, pairs=info, within=wr, depth=depth, verdict=verdict(R)), open(f"{out}/result.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1])
