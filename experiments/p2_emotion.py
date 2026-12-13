"""Phase 2, step 7: experience words. Do models organise emotion words like humans rate them (NRC VAD)?

Measurement only. Pre-registration: FINDINGS 2026-12-13 00:59 UTC (H-021).

The NRC VAD lexicon (Mohammad 2018/2025; free for non-commercial research, may not be redistributed) is
downloaded to data/external/ (git-ignored). Only derived statistics are committed.

Words: alphabetic, 3-12 letters, a single token with a leading space in the Qwen2.5 tokenizer (a frequency proxy),
stratified over valence x arousal terciles, 360 words (seed 0), split 50/50 into train/test words (seed 0).
Carriers (target = the word's last token): "The word is {w}." and "She wrote down the word {w}."; states averaged.

    python3 -m experiments.p2_emotion extract --models qwen0.5b,...
    python3 -m experiments.p2_emotion analyse

Analysis (definitions fixed here):
  probe: ridge (alpha chosen by 5-fold CV on train words from {1,10,100,1000}) from the state at layer l to each of
         V, A, D. Layer chosen on train words by 5-fold CV Spearman; reported once on test words (Spearman).
  rsa_human: Spearman between the model's cosine RDM (mean-centred, all 360 words) and the Euclidean RDM in VAD space,
         at the layer nearest 0.5 relative depth.
  rsa_cross: Spearman between two models' RDMs at 0.5 depth; partial_vad: the same with the VAD RDM partialled out.
"""
import io
import json
import os
import random
import sys
import urllib.request
import zipfile

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXT = os.path.join(ROOT, "data", "external", "nrc_vad")
LEX = os.path.join(EXT, "NRC-VAD-Lexicon", "NRC-VAD-Lexicon.txt")
URL = "https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon.zip"
CARRIERS = ["The word is {w}.", "She wrote down the word {w}."]
N_WORDS = 360
MODELS = ["qwen0.5b", "qwen1.5b", "qwen3b", "smollm1.7b", "olmo1b", "pythia1.4b", "rand:qwen1.5b"]
RANDOM = ["rand:qwen1.5b"]


def lexicon():
    if not os.path.exists(LEX):
        os.makedirs(EXT, exist_ok=True)
        import subprocess  # urllib gets HTTP 406 from this host; curl works
        data = subprocess.run(["curl", "-sSL", URL], check=True, capture_output=True).stdout
        zipfile.ZipFile(io.BytesIO(data)).extractall(EXT)
    out = {}
    for line in open(LEX, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) == 4 and p[0].isalpha():
            try:
                out[p[0]] = tuple(float(x) for x in p[1:])
            except ValueError:
                pass
    return out


def words():
    from transformers import AutoTokenizer
    from lab.models import MODELS as M
    tok = AutoTokenizer.from_pretrained(M["qwen1.5b"][0], revision=M["qwen1.5b"][1])
    lex = lexicon()
    cand = sorted(w for w in lex if 3 <= len(w) <= 12 and w.islower() and len(tok.encode(" " + w)) == 1)
    v = np.array([lex[w][0] for w in cand]); a = np.array([lex[w][1] for w in cand])
    vb = np.digitize(v, np.quantile(v, [1 / 3, 2 / 3])); ab = np.digitize(a, np.quantile(a, [1 / 3, 2 / 3]))
    rng = random.Random(0)
    chosen = []
    for i in range(3):
        for j in range(3):
            cell = [w for w, x, y in zip(cand, vb, ab) if x == i and y == j]
            chosen += rng.sample(cell, min(N_WORDS // 9, len(cell)))
    chosen = sorted(chosen)
    rng.shuffle(chosen)
    split = {w: ("train" if k < len(chosen) // 2 else "test") for k, w in enumerate(chosen)}
    return sorted(chosen), {w: lex[w] for w in chosen}, split


def cache_dir(m):
    return os.path.join(ROOT, "cache", "emotion_v1", m.replace(":", "_"))


def do_extract(models_):
    from lab.extract import extract
    from lab.runs import Logger
    ws, _, _ = words()
    facts = []
    for c in CARRIERS:
        for w in ws:
            t = c.format(w=w)
            s = t.index(w)
            facts.append(dict(id=len(facts), prompt=t, subj_start=s, subj_end=s + len(w), answer="."))
    os.makedirs(os.path.join(ROOT, "runs", "p2_emotion"), exist_ok=True)
    log = Logger(os.path.join(ROOT, "runs", "p2_emotion", "log.txt"))
    log(f"[emotion] {len(ws)} words x {len(CARRIERS)} carriers")
    for m in models_:
        extract(m, facts, cache_dir(m), batch_size=64, log=log)


def states(m, n):
    from lab.extract import load_cache
    X, _ = load_cache(cache_dir(m), "subj")
    X = X.astype(np.float64)
    return (X[:, :n] + X[:, n:2 * n]) / 2  # (L+1, n, d), mean over carriers


def rdm(X):
    X = X - X.mean(0)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    D = 1 - X @ X.T
    return D[np.triu_indices(len(X), 1)]


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    def res(a):
        b = np.c_[np.ones_like(rz), rz]
        return a - b @ np.linalg.lstsq(b, a, rcond=None)[0]
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def ridge_fit(X, y, alpha):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda Xn: ((Xn - mu) / sd) @ w + y.mean()


def ridge_dual(X, y, alpha):
    """Kernel form (n << d)."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    K = Z @ Z.T
    c = np.linalg.solve(K + alpha * np.eye(len(Z)), y - y.mean())
    return lambda Xn: (((Xn - mu) / sd) @ Z.T) @ c + y.mean()


def cv_score(X, y, alpha, k=5):
    idx = np.arange(len(y)); folds = np.array_split(np.random.default_rng(0).permutation(idx), k)
    pred = np.zeros(len(y))
    for f in folds:
        tr = np.setdiff1d(idx, f)
        pred[f] = ridge_dual(X[tr], y[tr], alpha)(X[f])
    return float(spearmanr(pred, y)[0])


def analyse():
    ws, vad, split = words()
    n = len(ws)
    Y = np.array([vad[w] for w in ws])
    tr = np.array([split[w] == "train" for w in ws])
    ms = [m for m in MODELS if os.path.exists(os.path.join(cache_dir(m), "meta.json"))]
    H = {m: states(m, n) for m in ms}
    res = dict(n_words=n, models=ms, probe={}, rsa_human={}, rsa_cross={})
    vad_rdm = np.array([np.linalg.norm(Y[i] - Y[j]) for i in range(n) for j in range(i + 1, n)])
    mids = {}
    for m in ms:
        L = H[m].shape[0] - 1
        layers = sorted(set(int(round(f * L)) for f in np.linspace(0.1, 1.0, 10)))
        res["probe"][m] = {}
        for di, dim in enumerate("VAD"):
            y = Y[:, di]
            best = None
            for l in layers:
                for alpha in (1, 10, 100, 1000):
                    s = cv_score(H[m][l][tr], y[tr], alpha * H[m].shape[2] / 100)
                    if best is None or s > best[0]:
                        best = (s, l, alpha)
            s, l, alpha = best
            f = ridge_dual(H[m][l][tr], y[tr], alpha * H[m].shape[2] / 100)
            test = float(spearmanr(f(H[m][l][~tr]), y[~tr])[0])
            res["probe"][m][dim] = dict(cv_train=s, layer=l, rel_depth=l / L, alpha=alpha, test_spearman=test)
        mid = int(round(0.5 * L)); mids[m] = rdm(H[m][mid])
        res["rsa_human"][m] = float(spearmanr(mids[m], vad_rdm)[0])
        print(m, {d: round(v["test_spearman"], 3) for d, v in res["probe"][m].items()}, "rsa_human", round(res["rsa_human"][m], 3), flush=True)
    for i, a in enumerate(ms):
        for b in ms[i + 1:]:
            res["rsa_cross"][f"{a}|{b}"] = dict(raw=float(spearmanr(mids[a], mids[b])[0]),
                                                partial_vad=partial_spearman(mids[a], mids[b], vad_rdm))
    json.dump(res, open(os.path.join(ROOT, "runs", "p2_emotion", "results.json"), "w"), indent=1)
    for k, v in res["rsa_cross"].items():
        print(k, round(v["raw"], 3), round(v["partial_vad"], 3))


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        do_extract(sys.argv[3].split(",") if len(sys.argv) > 3 else MODELS)
    else:
        analyse()
