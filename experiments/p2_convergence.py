"""Phase 2, step 6: convergence over training (Pythia checkpoints) on the stimulus bank.

Pre-registration: FINDINGS 2026-12-12 20:00 UTC (H-019). Needs bank caches for the checkpoints:
    python3 -m experiments.p2_bank_extract --models pythia160m@step0,...,pythia410m@step143000
then
    python3 -m experiments.p2_convergence
Writes runs/p2_convergence/results.json and the Atlas view runs/views/convergence.json.

Per checkpoint (model x step), with the definitions of experiments/p2_structure.py:
  xfam : cross-family alignment = mean over REFS of linear CKA between the checkpoint's layer at relative
         depth 0.5 and the reference's layer at relative depth 0.5, on the core rows.
  xfam_best : same, but max over the checkpoint's layers (reference fixed at 0.5).
  xsize : CKA(pythia160m@s at 0.5, pythia410m@s at 0.5), same step s.
  lang : peak over layers >= 1 of EN -> {de, fr} retrieval (mean of de, fr).
  sense : peak over layers >= 1 of the same-sense minus other-sense margin.
Core rows: the structure core (English concepts, non-invented, + relation heads/tails); outlier rows are dropped
using the sink mask over all checkpoints and references.
"""
import itertools
import json
import os

import numpy as np
from scipy.stats import spearmanr

from experiments.p2_bank_extract import cache_dir
from experiments.p2_structure import LANGS, load, nn_retrieval
from lab.runs import Logger
from lab.similarity import linear_cka, sink_mask

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STEPS = [0, 64, 512, 2000, 8000, 32000, 143000]
SIZES = ["pythia160m", "pythia410m"]
REFS = ["qwen1.5b", "smollm1.7b", "olmo1b"]
FLOOR = "rand:pythia410m"


def mid(H):
    return H[int(round(0.5 * (H.shape[0] - 1)))]


def main():
    import argparse
    global STEPS, SIZES, REFS
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default=",".join(SIZES))
    ap.add_argument("--steps", default=",".join(map(str, STEPS)))
    ap.add_argument("--refs", default=",".join(REFS))
    ap.add_argument("--final", default="", help="name whose cache stands for the last step (e.g. olmo1b = main)")
    ap.add_argument("--out", default="p2_convergence")
    a = ap.parse_args()
    SIZES, STEPS, REFS = a.sizes.split(","), [int(x) for x in a.steps.split(",")], a.refs.split(",")
    out_dir = os.path.join(ROOT, "runs", a.out)
    os.makedirs(out_dir, exist_ok=True)
    log = Logger(os.path.join(out_dir, "log.txt"))
    rows = [json.loads(line) for line in open(os.path.join(ROOT, "data", "stimuli", "bank_v1.jsonl"))]
    ckpts = [f"{s}@step{t}" for s in SIZES for t in STEPS]
    ms = [m for m in ckpts + REFS + [FLOOR] if os.path.exists(os.path.join(cache_dir(m), "meta.json"))]
    ms = [m for m in ms if not (a.final and m == f"{SIZES[0]}@step{STEPS[-1]}")]
    missing = [m for m in ckpts + REFS + [FLOOR] if m not in ms]
    log(f"[conv] models {len(ms)}; missing {missing}")
    H = {m: load(m)[0] for m in ms}
    if a.final:  # alias: the final released model stands for the last listed step
        H[f"{SIZES[0]}@step{STEPS[-1]}"] = load(a.final)[0]
        ms.append(f"{SIZES[0]}@step{STEPS[-1]}")
    core = [i for i, r in enumerate(rows) if r["type"] == "concept" and r["category"] != "invented"]
    core += [i for i, r in enumerate(rows) if r["type"] in ("relation", "relation_tail")]
    keep = np.ones(len(core), bool)
    for m in ms:
        for lyr in range(1, H[m].shape[0]):
            keep &= sink_mask(H[m][lyr][core], ratio=5.0)
    core = [c for c, k in zip(core, keep) if k]
    log(f"[conv] core rows {len(core)} (dropped {int((~keep).sum())})")

    tr_rows = {r["id"]: i for i, r in enumerate(rows)}
    concepts = [r["concept"] for r in rows if r["type"] == "concept" and all(f"c:{r['concept']}:{lg}" in tr_rows for lg in LANGS)]
    en = [tr_rows[f"c:{c}"] for c in concepts]
    srows = [(i, r) for i, r in enumerate(rows) if r["type"] == "sense"]

    def lang_peak(X):
        best = 0.0
        for lyr in range(1, X.shape[0]):
            E = X[lyr][en]; E = E - E.mean(0)
            v = []
            for lg in ("de", "fr"):
                T = X[lyr][[tr_rows[f"c:{c}:{lg}"] for c in concepts]]
                v.append(nn_retrieval(E, T - T.mean(0)))
            best = max(best, float(np.mean(v)))
        return best

    def sense_peak(X):
        best = -1.0
        for lyr in range(1, X.shape[0]):
            Z = X[lyr][[i for i, _ in srows]]; Z = Z - Z.mean(0)
            Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True); S = Zn @ Zn.T
            same, other = [], []
            for p, q in itertools.combinations(range(len(srows)), 2):
                rp, rq = srows[p][1], srows[q][1]
                if rp["concept"] != rq["concept"]:
                    continue
                (same if rp["sense"] == rq["sense"] else other).append(S[p, q])
            best = max(best, float(np.mean(same) - np.mean(other)))
        return best

    res = dict(core=len(core), steps=STEPS, refs=[r for r in REFS if r in H], per={})
    for m in [x for x in ckpts + [FLOOR] if x in H]:
        X = H[m]
        xf = [linear_cka(mid(X)[core], mid(H[r])[core]) for r in REFS if r in H]
        xb = [max(linear_cka(X[l][core], mid(H[r])[core]) for l in range(1, X.shape[0])) for r in REFS if r in H]
        res["per"][m] = dict(xfam=float(np.mean(xf)), xfam_best=float(np.mean(xb)), lang=lang_peak(X), sense=sense_peak(X))
        log(f"[conv] {m}: " + " ".join(f"{k}={v:.3f}" for k, v in res["per"][m].items()))
    res["xsize"] = {}
    for t in STEPS:
        m1, m2 = f"pythia160m@step{t}", f"pythia410m@step{t}"
        if m1 in H and m2 in H:
            res["xsize"][str(t)] = float(linear_cka(mid(H[m1])[core], mid(H[m2])[core]))
    log(f"[conv] xsize: {res['xsize']}")
    trend = {}
    for s in SIZES:
        ts = [t for t in STEPS if f"{s}@step{t}" in res["per"]]
        for k in ("xfam", "xfam_best", "lang", "sense"):
            vals = [res["per"][f"{s}@step{t}"][k] for t in ts]
            trend[f"{s}|{k}"] = float(spearmanr(ts, vals)[0]) if len(ts) > 2 else None
    ts = [int(t) for t in res["xsize"]]
    trend["xsize"] = float(spearmanr(ts, [res["xsize"][str(t)] for t in ts])[0]) if len(ts) > 2 else None
    res["trend_spearman"] = trend
    log(f"[conv] trends: {json.dumps(trend)}")
    json.dump(res, open(os.path.join(out_dir, "results.json"), "w"), indent=1)
    view = dict(kind="lines", title="Convergence over training (Pythia checkpoints)", x="training step", series={})
    for s in SIZES:
        for k in ("xfam", "xfam_best", "lang", "sense"):
            view["series"][f"{s} {k}"] = [[t, res["per"][f"{s}@step{t}"][k]] for t in STEPS if f"{s}@step{t}" in res["per"]]
    view["series"]["160m vs 410m CKA"] = [[int(t), v] for t, v in res["xsize"].items()]
    json.dump(view, open(os.path.join(ROOT, "runs", "views", ("convergence.json" if a.out == "p2_convergence" else a.out + ".json")), "w"), indent=1)
    log("[conv] done")


if __name__ == "__main__":
    main()
