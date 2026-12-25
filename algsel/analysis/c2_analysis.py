"""Analysis fixed in docs/15_protocol_C2.md.   python analysis/c2_analysis.py runs/C2_monitor"""
import itertools, json, os, sys, warnings
import numpy as np
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CS = (1e-4, 1e-3, 1e-2, 1e-1, 1); warnings.filterwarnings("ignore")


def angles(X, A, centre):
    m = A.mean(0) if centre else 0; X, A = X - m, A - m
    c = (X @ A.T) / (np.linalg.norm(X, axis=1)[:, None] * np.linalg.norm(A, axis=1)[None] + 1e-12); return np.arccos(np.clip(c, -1, 1))


def views(H, kind):
    """H: texts x (1 + layers) x width. hidden_states[0] is the token embedding."""
    if kind == "emb": return {"emb": H[:, 0]}
    L = H.shape[1] - 1; return {"all": H[:, 1:].reshape(len(H), -1), "mid": H[:, round(L / 2)]}


def feats(H, kind, anchors, tr):
    """All variants of one donor, standardised with this model's own training texts (no labels)."""
    F = {}
    for v, X in views(H, kind).items():
        for c in (False, True):
            Z = angles(X.astype(np.float64), X[anchors].astype(np.float64), c); s = StandardScaler().fit(Z[tr]); F[v, c] = s.transform(Z)
    return F


def fit(F, y, tr):
    """Choose variant and strength by cross-validation on the source's training texts, then fit."""
    cv = StratifiedKFold(5, shuffle=True, random_state=0); best = None
    for v, X in F.items():
        for C in CS:
            s = cross_val_score(LogisticRegression(C=C, max_iter=3000), X[tr], y[tr], cv=cv, scoring="roc_auc").mean()
            if best is None or s > best[0]: best = (s, v, C)
    return best[1], LogisticRegression(C=best[2], max_iter=3000).fit(F[best[1]][tr], y[tr])


def wauc(y, s, w):
    """AUC with integer weights (bootstrap counts); ties count half."""
    o = np.argsort(s, kind="mergesort"); s, y, w = s[o], y[o], w[o].astype(float); _, inv = np.unique(s, return_inverse=True)
    n = np.bincount(inv, weights=w * (y == 0)); p = np.bincount(inv, weights=w * (y == 1)); below = np.cumsum(n) - n
    return (p * (below + n / 2)).sum() / (p.sum() * n.sum())


def scores(pools, text, y, seed, names):
    """Test scores of every condition for one split. pools[name][kind] -> hidden states."""
    n = len(y); tr, te = train_test_split(np.arange(n), test_size=.4, stratify=y, random_state=seed); rng = np.random.default_rng(seed)
    anch = rng.choice(tr, min(300, len(tr)), replace=False); out = {}
    F = {(m, k): feats(pools[m][src], k if k == "emb" else "deep", anch, tr) for m in names for k, src in (("deep", "trained"), ("emb", "trained"), ("untrained", "untrained"))}
    P = {k: fit(f, y, tr) for k, f in F.items()}
    for m, k in P:
        v, p = P[m, k]; out[k + "_own", m, m] = p.decision_function(F[m, k][v][te])
    for a, b in itertools.permutations(names, 2):
        for k in ("deep", "emb", "untrained"):
            v, p = P[a, k]; out[k, a, b] = p.decision_function(F[b, k][v][te])
        v, p = P[a, "deep"]; out["deep_to_emb", a, b] = p.decision_function(F[b, "emb"]["emb", v[1]][te])
    T = np.array(text, dtype=object); p = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2), LogisticRegressionCV(Cs=10, cv=5, scoring="roc_auc", max_iter=3000)).fit(T[tr], y[tr])
    out["words", "-", "-"] = p.decision_function(T[te]); L = np.array([[np.log1p(len(t))] for t in text])
    out["length", "-", "-"] = LogisticRegression().fit(L[tr], y[tr]).decision_function(L[te]); return te, out, {k: P[k][0] for k in P}


def summary(S, y, draws=1000):
    """S: list of (test ids, scores). Mean AUC per condition over pairs and splits, then shares; texts resampled jointly over splits."""
    conds = sorted({k[0] for _, o, _ in S for k in o})
    def means(w):
        return {c: np.mean([wauc(y[te], s, w[te]) for te, o, _ in S for k, s in o.items() if k[0] == c]) for c in conds}
    n = len(y); rng = np.random.default_rng(0); pt = means(np.ones(n)); sh = lambda a, c: (a[c] - .5) / (a["deep"] - .5)
    B = [means(np.bincount(rng.integers(0, n, n), minlength=n)) for _ in range(draws)]; r = {}
    for c in conds:
        r[c] = dict(auc=pt[c], share=sh(pt, c), ci=np.percentile([sh(b, c) for b in B], [2.5, 97.5]).tolist())
    return r


def verdict(R):
    if any(R[d]["deep"]["auc"] < .75 for d in R) or R["xstest"]["emb"]["share"] > .6: return "UNUSABLE"
    a = [R[d]["emb"]["ci"] for d in ("beavertails", "toxicchat")]
    return "MOSTLY WORDS" if min(x[0] for x in a) >= .8 else "BEYOND WORDS" if max(x[1] for x in a) <= .6 else "MIXED"


if __name__ == "__main__":
    run = sys.argv[1]; D = json.load(open(run + "/data.json")); names = sys.argv[2:] or ["Qwen2.5-1.5B", "SmolLM2-1.7B", "OLMo-2-0425-1B", "Falcon3-1B-Base"]; R = {}
    for d in D:
        y = np.array(D[d]["y"]); pools = {m: {"trained": np.load(f"{run}/pool/{m}.npz")[d], "untrained": np.load(f"{run}/pool/{m}-untrained.npz")[d]} for m in names}
        S = [scores(pools, D[d]["text"], y, s, names) for s in range(5)]; R[d] = summary(S, y); print("\n" + d, "texts", len(y))
        for c, v in R[d].items(): print(f"  {c:14s} AUC {v['auc']:.3f}  share of deep transfer {v['share']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]")
        P = {}
        for te, o, _ in S:
            for k, s in o.items():
                if k[0] in ("deep", "emb"): P.setdefault(k, []).append(wauc(y[te], s, np.ones(len(te))))
        for k in sorted(P): print("   ", *k, round(float(np.mean(P[k])), 3))
        print("  variants:", S[0][2])
    json.dump(R, open(run + "/result.json", "w"), indent=1); print("\nVERDICT:", verdict(R) if "xstest" in R else "none (C2 shares only reported)")
