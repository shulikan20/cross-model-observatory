"""H-016 confirmatory test on NEW words (lab/data/h016_words.py; pre-registered FINDINGS 2026-12-13 ~05:2x).
Per-item cross-model neighbourhood agreement (kNN overlap, k = 10, within the 120-word pool, mean-centred cosine)
at relative depth 0.5, averaged over all pairs of the 8 trained models; random-init models scored separately.

    python3 -m experiments.p2_h016_confirm
"""
import itertools, json, os
import numpy as np
from experiments.p2_structure import RANDOM, TRAINED, knn_sets
from lab.data.h016_words import rows as h016_rows
from lab.extract import extract, load_cache
from lab.runs import Logger, dump

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CACHE = os.path.join(ROOT, "cache", "h016_v1")


def per_item(ms, R):
    sets = {}
    for m in ms:
        X, _ = load_cache(os.path.join(CACHE, m.replace(":", "_")), "subj")
        sets[m] = knn_sets(X[int(round(0.5 * (X.shape[0] - 1)))].astype(np.float64), k=10)
    return np.array([np.mean([len(set(sets[x][i]) & set(sets[y][i])) / 10 for x, y in itertools.combinations(ms, 2)])
                     for i in range(len(R))])


def analyse(agree, R, seed=0):
    from wordfreq import zipf_frequency as zf
    import pandas as pd, statsmodels.formula.api as smf
    d = pd.DataFrame(dict(agree=agree, basis=[r["basis"] for r in R], cat=[r["category"] for r in R],
                          zipf=[zf(r["target"], "en") for r in R]))
    diff = d[d.basis == "nature"].agree.mean() - d[d.basis == "convention"].agree.mean()
    rng = np.random.default_rng(seed); cats = {b: sorted(d[d.basis == b].cat.unique()) for b in ("nature", "convention")}
    bs = []
    for _ in range(5000):  # cluster bootstrap: resample categories within basis
        m = {b: np.mean(np.concatenate([d[d.cat == c].agree.values for c in rng.choice(cats[b], len(cats[b]))])) for b in cats}
        bs.append(m["nature"] - m["convention"])
    fit = smf.ols("agree ~ C(basis, Treatment('convention')) + zipf", d).fit()
    k = [n for n in fit.params.index if "basis" in n][0]
    return dict(nature=float(d[d.basis == "nature"].agree.mean()), convention=float(d[d.basis == "convention"].agree.mean()),
                diff=float(diff), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                ols_coef=float(fit.params[k]), ols_p=float(fit.pvalues[k]), zipf_coef=float(fit.params["zipf"]),
                per_cat=d.groupby(["basis", "cat"]).agree.mean().round(3).to_dict().__repr__())


def main():
    run = os.path.join(ROOT, "runs", "p2-h016-confirm"); os.makedirs(run, exist_ok=True)
    log = Logger(os.path.join(run, "log.txt"))
    R = h016_rows()
    facts = [dict(id=k, row_id=r["id"], prompt=r["text"], subj_start=r["text"].rindex(r["target"]),
                  subj_end=r["text"].rindex(r["target"]) + len(r["target"]), answer=".") for k, r in enumerate(R)]
    for m in TRAINED + RANDOM:
        extract(m, facts, os.path.join(CACHE, m.replace(":", "_")), batch_size=64, log=log)
    res = dict(trained=analyse(per_item(TRAINED, R), R), random=analyse(per_item(RANDOM, R), R))
    dump(res, os.path.join(run, "result.json"))
    log(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
