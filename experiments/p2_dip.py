"""Early-training dip probe (exploratory; expectations FINDINGS 2026-12-13 ~05:2x). Dense early Pythia checkpoints.
Per checkpoint (size x step), on the bank core rows (sink-masked as in p2_convergence), mid layer = depth 0.5:
  xfam    mean linear CKA to REFS (mid layers)              [as in H-019]
  init    CKA(mid layer at step s, mid layer at step 0)     persistence of the initial structure
  embed   CKA(mid layer at step s, layer 0 at step s)       how much of the mid geometry is the input embedding
  emb0    CKA(layer 0 at step s, layer 0 at step 0)         change of the embedding itself
  aniso   mean pairwise cosine of uncentred mid states      common-direction dominance
  erank   effective rank (exp entropy of normalised eigenvalues) of centred mid states
"""
import json, os
import numpy as np
from experiments.p2_bank_extract import cache_dir
from experiments.p2_structure import load
from lab.runs import Logger, dump
from lab.similarity import linear_cka, sink_mask

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STEPS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 8000, 143000]
SIZES = ["pythia160m", "pythia410m"]
REFS = ["qwen1.5b", "smollm1.7b", "olmo1b"]
mid = lambda H: H[int(round(0.5 * (H.shape[0] - 1)))]


def erank(X):
    X = X - X.mean(0); s = np.linalg.svd(X, compute_uv=False) ** 2; p = s / s.sum()
    return float(np.exp(-(p * np.log(p + 1e-30)).sum()))


def aniso(X):
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True); S = Xn @ Xn.T
    return float((S.sum() - len(X)) / (len(X) * (len(X) - 1)))


def main():
    out = os.path.join(ROOT, "runs", "p2-dip"); os.makedirs(out, exist_ok=True)
    log = Logger(os.path.join(out, "log.txt"))
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "stimuli", "bank_v1.jsonl"))]
    ck = [f"{s}@step{t}" for s in SIZES for t in STEPS]
    ms = [m for m in ck + REFS if os.path.exists(os.path.join(cache_dir(m), "meta.json"))]
    log(f"[dip] missing {[m for m in ck + REFS if m not in ms]}")
    H = {m: load(m)[0] for m in ms}
    core = [i for i, r in enumerate(rows) if r["type"] == "concept" and r["category"] != "invented"]
    core += [i for i, r in enumerate(rows) if r["type"] in ("relation", "relation_tail")]
    keep = np.ones(len(core), bool)
    for m in ms:
        for l in range(1, H[m].shape[0]):
            keep &= sink_mask(H[m][l][core], ratio=5.0)
    core = [c for c, k in zip(core, keep) if k]
    log(f"[dip] core rows {len(core)}")
    res = dict(core=len(core), steps=STEPS, per={})
    for s in SIZES:
        z = f"{s}@step0"
        for t in STEPS:
            m = f"{s}@step{t}"
            if m not in H:
                continue
            X = H[m]; M = mid(X)[core]
            res["per"][m] = dict(step=t, size=s,
                                 xfam=float(np.mean([linear_cka(M, mid(H[r])[core]) for r in REFS if r in H])),
                                 init=float(linear_cka(M, mid(H[z])[core])) if z in H else None,
                                 embed=float(linear_cka(M, X[0][core])),
                                 emb0=float(linear_cka(X[0][core], H[z][0][core])) if z in H else None,
                                 aniso=aniso(M), erank=erank(M))
            log(f"[dip] {m}: " + " ".join(f"{k}={v:.3f}" for k, v in res["per"][m].items() if isinstance(v, float)))
    dump(res, os.path.join(out, "results.json"))


if __name__ == "__main__":
    main()
