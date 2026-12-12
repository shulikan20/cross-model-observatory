"""Post-hoc (exploratory) follow-up to the formation RDM comparison.

The pre-planned RDM over (match, flipped, pieces-present) cells correlated 0.5-0.8 between trained
models and a random-init model: it is dominated by which text is present. This script asks whether
trained models share structure *beyond* what a random network gives, using two RDMs with the
text-content confound reduced, and partial Spearman correlations that control for the random-init RDM.

  items : full-stage states (all 3 pieces), averaged over the 6 orders, one row per world variant.
  twin  : twin-difference vectors h(flipped) - h(not flipped) per (world, match), full stage.
          The twins differ only by the property word, so this RDM compares how models encode
          "which property", across worlds.

Output: runs/p2-formation/rdm2.json
"""
import glob
import itertools
import json
import os

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN = os.path.join(ROOT, "runs", "p2-formation")
CACHE = os.path.join(ROOT, "cache", "p2-formation")
FRACS = [0.25, 0.5, 0.75, 1.0]
RAND = "rand_qwen1.5b"


def cosd_rdm(M):
    M = M - M.mean(0, keepdims=True)
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    D = 1 - M @ M.T
    return D[np.triu_indices(len(M), 1)]


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    def resid(a, b):
        b1 = np.c_[np.ones_like(b), b]
        return a - b1 @ np.linalg.lstsq(b1, a, rcond=None)[0]
    ex, ey = resid(rx, rz), resid(ry, rz)
    return float(np.corrcoef(ex, ey)[0, 1])


def rdms_for(model, worlds):
    B = json.load(open(os.path.join(RUN, f"{model}_behaviour.json")))
    Z = np.load(os.path.join(CACHE, f"{model}.npz"))
    jobs, Hl = Z["jobs"], Z["H_last"].astype(np.float64)
    L = B["L"]
    full = {}
    for k, (wi, oi, st) in enumerate(jobs):
        if st == 3:
            full.setdefault(int(wi), []).append(k)
    keys = sorted(full)
    out = {}
    for f in FRACS:
        l = min(int(round(f * L)), L)
        items = np.array([Hl[full[w], l].mean(0) for w in keys])
        by = {}
        for w, v in zip(keys, items):
            ww = worlds[w]
            by[(ww["world"], bool(ww["match"]), bool(ww["flipped"]))] = v
        tk = sorted({(a, m) for a, m, _ in by})
        twin = np.array([by[(a, m, True)] - by[(a, m, False)] for a, m in tk if (a, m, True) in by and (a, m, False) in by])
        out[f] = dict(items=cosd_rdm(items), twin=cosd_rdm(twin))
    return out


def main():
    W = json.load(open(os.path.join(RUN, "worlds.json")))
    worlds = W["worlds"]
    models = [os.path.basename(p)[: -len("_behaviour.json")] for p in sorted(glob.glob(os.path.join(RUN, "*_behaviour.json")))]
    models = [m for m in models if os.path.exists(os.path.join(CACHE, f"{m}.npz"))]
    R = {m: rdms_for(m, worlds) for m in models}
    res = {}
    for kind in ("items", "twin"):
        for a, b in itertools.combinations(models, 2):
            row = {}
            for f in FRACS:
                x, y = R[a][f][kind], R[b][f][kind]
                raw = float(spearmanr(x, y)[0])
                part = None
                if RAND not in (a, b):
                    part = partial_spearman(x, y, R[RAND][f][kind])
                row[str(f)] = dict(raw=raw, partial_rand=part)
            res[f"{kind}|{a}|{b}"] = row
            print(f"{kind:5s} {a:>14s}|{b:<14s} " + " ".join(
                f"{f}:{row[str(f)]['raw']:+.2f}" + (f"/{row[str(f)]['partial_rand']:+.2f}" if row[str(f)]['partial_rand'] is not None else "")
                for f in FRACS))
    json.dump(res, open(os.path.join(RUN, "rdm2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
