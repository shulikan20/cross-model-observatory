"""docs/16_plan_C2b.md.   python analysis/c2b_beyond_words.py runs/C2_monitor"""
import json, os, sys
import numpy as np
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
sys.path.insert(0, os.path.dirname(__file__)); import c2_analysis as A


def word_score(text, X, y, tr, te, C):
    """Word counts and embedding features X, stacked on out-of-fold scores of the training texts."""
    T = np.array(text, dtype=object); cv = StratifiedKFold(5, shuffle=True, random_state=1)
    ms = [(make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2), LogisticRegressionCV(Cs=10, cv=5, scoring="roc_auc", max_iter=3000)), T), (LogisticRegression(C=C, max_iter=3000), X)]
    oof = np.stack([cross_val_predict(m, Z[tr], y[tr], cv=cv, method="decision_function") for m, Z in ms], 1)
    new = np.stack([m.fit(Z[tr], y[tr]).decision_function(Z[te]) for m, Z in ms], 1); s = oof.std(0)
    return LogisticRegression().fit(oof / s, y[tr]).decision_function(new / s)


def pair_sets(y, c, h=.05):
    """Unsafe x safe pairs close in word score: (unsafe higher, unsafe lower, tied)."""
    r = rankdata(c) / len(c); d = r[y == 1][:, None] - r[y == 0][None]; k = np.abs(d) <= h; return k & (d > 0), k & (d < 0), k & (d == 0)


def beats(y, s):
    d = s[y == 1][:, None] - s[y == 0][None]; return (d > 0) + .5 * (d == 0)


def matched(y, w, sets, wins):
    """Matched AUC per condition. w: integer weights of texts."""
    W = np.outer(w[y == 1], w[y == 0]).astype(float); up, lo, tie = (W * k for k in sets); t = up.sum() + lo.sum()
    P = up * (t / 2 / up.sum()) + lo * (t / 2 / lo.sum()) + tie; return np.tensordot(wins, P, 2) / P.sum()


def one_split(pools, text, y, seed, names, h=.05):
    te, out, _ = A.scores(pools, text, y, seed, names); n = len(y); tr, te2 = train_test_split(np.arange(n), test_size=.4, stratify=y, random_state=seed); assert (te == te2).all()
    anch = np.random.default_rng(seed).choice(tr, min(300, len(tr)), replace=False); R = {}
    for b in names:
        F = A.feats(pools[b]["trained"], "emb", anch, tr); v, p = A.fit(F, y, tr); c = word_score(text, F[v], y, tr, te, p.C)
        keys = [("own", b)] + [("own_untrained", b)] + [(k, a) for a in names if a != b for k in ("deep", "emb")]
        S = [out["deep_own", b, b], out["untrained_own", b, b]] + [out[k, a, b] for a in names if a != b for k in ("deep", "emb")]
        R[b] = dict(keys=[k for k, _ in keys], sets=pair_sets(y[te], c), fine=pair_sets(y[te], c, h / 2), wins=np.stack([beats(y[te], s) for s in S]).astype(np.float32), full=A.wauc(y[te], c, np.ones(len(te))))
    return te, R


def summarise(S, y, draws=1000):
    kinds = ("own", "deep", "emb", "own_untrained")
    def means(w):
        acc = {k: [] for k in kinds}
        for te, R in S:
            for r in R.values():
                for k, v in zip(r["keys"], matched(y[te], w[te], r["sets"], r["wins"])): acc[k].append((v))
        m = {k: float(np.mean(v)) for k, v in acc.items()}; m["kept"] = (m["deep"] - .5) / (m["own"] - .5); return m
    n = len(y); rng = np.random.default_rng(0); pt = means(np.ones(n)); B = [means(np.bincount(rng.integers(0, n, n), minlength=n)) for _ in range(draws)]
    return {k: dict(value=pt[k], ci=np.percentile([b[k] for b in B], [2.5, 97.5]).tolist()) for k in pt} | {"word_level_full_auc": float(np.mean([r["full"] for _, R in S for r in R.values()]))}


def pairs(S, y, which="sets"):
    """Kept share per directed pair (mean over splits before dividing), and overall. No weight in the verdict."""
    own, deep = {}, {}
    for te, R in S:
        for b, r in R.items():
            m = matched(y[te], np.ones(len(te)), r[which], r["wins"]); own.setdefault(b, []).append(m[0])
            i = 0
            for k, v in zip(r["keys"], m):
                if k == "deep": deep.setdefault((b, i), []).append(v); i += 1
    P = [(np.mean(v) - .5) / (np.mean(own[b]) - .5) for (b, _), v in deep.items()]
    return min(P), max(P), (np.mean([np.mean(v) for v in deep.values()]) - .5) / (np.mean([np.mean(v) for v in own.values()]) - .5)


def verdict(R):
    ok = {d: r for d, r in R.items() if r["emb"]["value"] <= .55 and r["own"]["ci"][0] > .55}
    if len(ok) < 2: return "UNREADABLE", sorted(ok)
    if all(r["kept"]["value"] >= .8 and r["kept"]["ci"][0] > .6 for r in ok.values()): return "SHARED BEYOND WORDS", sorted(ok)
    return ("MOSTLY WORDS MOVE" if sum(r["kept"]["value"] <= .5 for r in ok.values()) >= 2 else "PER DATA SET"), sorted(ok)


if __name__ == "__main__":
    run = sys.argv[1]; D = json.load(open(run + "/data.json")); names = sys.argv[2:] or ["Qwen2.5-1.5B", "SmolLM2-1.7B", "OLMo-2-0425-1B", "Falcon3-1B-Base"]; R = {}
    for d in D:
        y = np.array(D[d]["y"]); pools = {m: {"trained": np.load(f"{run}/pool/{m}.npz")[d], "untrained": np.load(f"{run}/pool/{m}-untrained.npz")[d]} for m in names}
        S = [one_split(pools, D[d]["text"], y, s, names) for s in range(5)]; R[d] = summarise(S, y); print("\n" + d, "| word-level score, all pairs: AUC %.3f" % R[d]["word_level_full_auc"])
        for k, v in R[d].items():
            if isinstance(v, dict): print(f"  matched {k:14s} {v['value']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]", flush=True)
        a, b, c = pairs(S, y); print(f"  kept share over the 12 pairs: {a:.2f} to {b:.2f}; all, matching at 2.5%: {pairs(S, y, 'fine')[2]:.3f}", flush=True)
    json.dump(R, open(run + "/beyond_words.json", "w"), indent=1); print("\nVERDICT:", *verdict(R))
