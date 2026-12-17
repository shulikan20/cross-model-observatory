"""E2 (FINDINGS 2026-12-17 pre-registration): corpus-statistics baseline for H-019 convergence.

Word-level PPMI-SVD (OWT shard 0, lowercased [a-z]+ words, top-50k vocabulary plus all target words) gives a
static vector per stimulus target; RSA and CKA between Pythia checkpoints and the reference families are then
reported raw and controlling for the PPMI structure.
    python3 experiments/p2_e2_conv_ppmi.py
"""
import json, os, re, sys, time
from collections import Counter
import numpy as np
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.p2_convergence import mid
from experiments.p2_structure import load
from lab import floors
from lab.similarity import linear_cka, sink_mask

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "p2-e2-conv-ppmi")
STEPS = [0, 64, 512, 2000, 8000, 32000, 143000]
SIZES = ["pythia160m", "pythia410m"]
REFS = ["qwen1.5b", "smollm1.7b", "olmo1b"]
WORD = re.compile(r"[a-z]+")


def log(*a):
    print(time.strftime("%H:%M:%S"), "[e2]", *a, flush=True)


def ppmi_words(targets, window, n_docs=None):
    import pyarrow.parquet as pq
    texts = pq.read_table(os.path.join(ROOT, "cache/r1x_data/Skylion007__openwebtext/plain_text/train-00000-of-00080.parquet")) \
        .column("text").to_pylist()[:n_docs]
    docs = [WORD.findall(t.lower()) for t in texts]
    cnt = Counter(w for d in docs for w in d)
    vocab = [w for w, _ in cnt.most_common(50000)]
    vs = set(vocab); vocab += [w for w in targets if w not in vs and cnt[w] > 0]
    idx = {w: i for i, w in enumerate(vocab)}
    ids = [np.array([idx[w] for w in d if w in idx], dtype=np.int64) for d in docs]
    # ids are already dense 0..V-1; ppmi_vectors' own top-k selection would drop forced targets, so do it here
    M = floors.cooccurrence(ids, np.arange(len(vocab)), window)
    P = floors.ppmi(M)
    from scipy.sparse.linalg import svds
    U, S, _ = svds(P, k=256)
    E = U * np.sqrt(S)
    info = dict(n_tokens=int(sum(map(len, ids))), vocab=len(vocab), window=window,
                target_counts={w: int(cnt[w]) for w in targets})
    return {w: E[idx[w]] for w in targets if w in idx}, info


def glove_words(targets, window=None, n_docs=None):
    """E2c baseline: GloVe 6B-300d vectors for the targets, from cache/glove6b300_subset.npz (built by
    scripts/glove_subset.py from the Stanford text file; plain-text parse, no pickle)."""
    z = np.load(os.path.join(ROOT, "cache", "glove6b300_subset.npz"))
    words = list(z["words"]); V = z["vecs"].astype(np.float64); idx = {w: i for i, w in enumerate(words)}
    return {w: V[idx[w]] for w in targets if w in idx}, dict(source="glove.6B.300d", target_counts={w: (100 if w in idx else 0) for w in targets})


BASE = os.environ.get("E2_BASELINE", "ppmi")
if BASE == "glove":
    OUT = OUT + "-glove"


def rdm(X):
    Xc = X - X.mean(0); Xn = Xc / np.linalg.norm(Xc, axis=1, keepdims=True)
    D = 1 - Xn @ Xn.T
    return D[np.triu_indices(len(X), 1)]


def partial_spearman(a, b, c):
    ra, rb, rc = (rankdata(v) for v in (a, b, c))
    def resid(y, x):
        X = np.c_[np.ones_like(x), x]; return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    ea, eb = resid(ra, rc), resid(rb, rc)
    return float(np.corrcoef(ea, eb)[0, 1])


def project_out(X, P, r):
    Pc = P - P.mean(0)
    U, _, _ = np.linalg.svd(Pc, full_matrices=False)
    Q = U[:, :r]
    Xc = X - X.mean(0)
    return Xc - Q @ (Q.T @ Xc)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = [json.loads(line) for line in open(os.path.join(ROOT, "data", "stimuli", "bank_v1.jsonl"))]
    ms = [f"{s}@step{t}" for s in SIZES for t in STEPS] + REFS + ["rand:pythia410m"]
    core = [i for i, r in enumerate(rows) if r["type"] == "concept" and r["category"] != "invented"]
    core += [i for i, r in enumerate(rows) if r["type"] in ("relation", "relation_tail")]
    keep = np.ones(len(core), bool)
    H = {}
    for m in ms:  # memory: keep only the mid layer of each model; the sink mask uses all layers, as in p2_convergence
        A = load(m)[0]
        for lyr in range(1, A.shape[0]):
            keep &= sink_mask(A[lyr][core], ratio=5.0)
        H[m] = mid(A)[None]
        del A
    core = [c for c, k in zip(core, keep) if k]
    tgt = {c: WORD.findall(rows[c]["target"].lower()) for c in core}
    words = sorted({w for v in tgt.values() for w in v})
    res = dict(n_core_h019_mask=len(core), variants={})
    for window in ((5, 2) if BASE == "ppmi" else (0,)):
        Ew, info = ppmi_words(words, window, n_docs=40000) if BASE == "ppmi" else glove_words(words)
        use = [c for c in core if tgt[c] and all(w in Ew for w in tgt[c])]
        P = np.array([np.mean([Ew[w] for w in tgt[c]], 0) for c in use])
        log(f"window {window}: rows {len(use)}/{len(core)}")
        dP = rdm(P)
        X = {m: H[m][0][use] for m in ms}
        dX = {m: rdm(X[m]) for m in ms}
        per = {}
        for m in [f"{s}@step{t}" for s in SIZES for t in STEPS] + ["rand:pythia410m"]:
            r = dict(cka_ppmi=float(linear_cka(X[m], P)), rsa_ppmi=float(spearmanr(dX[m], dP)[0]), refs={})
            for ref in REFS:
                r["refs"][ref] = dict(
                    rsa=float(spearmanr(dX[m], dX[ref])[0]), prsa=partial_spearman(dX[m], dX[ref], dP),
                    cka=float(linear_cka(X[m], X[ref])),
                    cka_po8=float(linear_cka(project_out(X[m], P, 8), project_out(X[ref], P, 8))),
                    cka_po32=float(linear_cka(project_out(X[m], P, 32), project_out(X[ref], P, 32))))
            for k in ("rsa", "prsa", "cka", "cka_po8", "cka_po32"):
                r[k] = float(np.mean([r["refs"][x][k] for x in REFS]))
            per[m] = r
            log(window, m, {k: round(v, 3) for k, v in r.items() if k != "refs"})
        refs_ppmi = {ref: dict(cka_ppmi=float(linear_cka(X[ref], P)), rsa_ppmi=float(spearmanr(dX[ref], dP)[0])) for ref in REFS}
        # verdict quantities (pre-registered)
        fin = [per[f"{s}@step143000"] for s in SIZES]
        ratio_final = float(np.mean([f["refs"][x]["prsa"] / f["refs"][x]["rsa"] for f in fin for x in REFS]))
        trend, gain = {}, {}
        for s in SIZES:
            v = [per[f"{s}@step{t}"] for t in STEPS]
            trend[s] = dict(raw=float(spearmanr(STEPS, [x["rsa"] for x in v])[0]), partial=float(spearmanr(STEPS, [x["prsa"] for x in v])[0]),
                            cka_ppmi=float(spearmanr(STEPS, [x["cka_ppmi"] for x in v])[0]))
            gain[s] = dict(raw=v[-1]["rsa"] - v[0]["rsa"], partial=v[-1]["prsa"] - v[0]["prsa"])
            gain[s]["frac"] = gain[s]["partial"] / gain[s]["raw"] if gain[s]["raw"] else None
        P1 = ratio_final >= 0.5
        P2 = all(trend[s]["partial"] >= 0.8 and gain[s]["frac"] >= 0.5 for s in SIZES)
        kill = ratio_final < 0.3 or all(gain[s]["frac"] < 0.3 for s in SIZES)
        res["variants"][f"w{window}"] = dict(info={k: v for k, v in info.items() if k != "target_counts"}, n_rows=len(use),
                                             per=per, refs_ppmi=refs_ppmi, ratio_final=ratio_final, trend=trend, gain=gain,
                                             P1=bool(P1), P2=bool(P2), kill=bool(kill),
                                             low_count_targets=sorted([w for w, n in info["target_counts"].items() if n < 20]))
        log(window, "ratio_final", round(ratio_final, 3), "trend", trend, "gain", gain, "P1", P1, "P2", P2, "kill", kill)
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
