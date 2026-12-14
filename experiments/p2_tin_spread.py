"""G5b: is the convention advantage in G5 explained by the spread of the vision RDM? (FINDINGS 2026-12-14 G5b)"""
import json
import os

import numpy as np
from scipy.stats import spearmanr

from experiments.p2_tin_convention import CLASSES, LMS, ROOT, VC, WC
from experiments.p2_vision import partial_spearman, protos, rdm, tri
from lab.data.tinyimagenet import GROUPS
from lab.extract import load_cache


def main(n=400, seed=1):
    lab = np.array(json.load(open(os.path.join(VC, "labels.json"))))
    idx = list(range(len(CLASSES)))
    P = {v: protos(np.load(os.path.join(VC, f"{v}.npz"))["cls"].astype(np.float64), lab, idx) for v in ["dinov2s", "vit-sup", "vit-rand"]}
    W = {}
    for m in LMS[:5]:
        X, _ = load_cache(os.path.join(WC, m), "subj"); W[m] = X[int(round(0.5 * (X.shape[0] - 1)))].astype(np.float64)
    conv = {CLASSES.index(c) for c in GROUPS["convention"]}
    rng = np.random.default_rng(seed); rows = []
    for _ in range(n):
        ks = sorted(rng.choice(len(CLASSES), 16, replace=False).tolist())
        Dr = tri(rdm(P["vit-rand"][ks])); r, cv = [], []
        for v in ["dinov2s", "vit-sup"]:
            Dv = tri(rdm(P[v][ks])); cv.append(Dv.std() / Dv.mean())
            r += [partial_spearman(Dv, tri(rdm(W[m][ks])), Dr) for m in W]
        rows.append((float(np.mean(r)), float(np.mean(cv)), sum(k in conv for k in ks)))
    a = np.array(rows); z = lambda x: (x - x.mean()) / x.std()
    X1 = np.c_[np.ones(n), z(a[:, 2])]; X2 = np.c_[np.ones(n), z(a[:, 1]), z(a[:, 2])]
    b1 = np.linalg.lstsq(X1, a[:, 0], rcond=None)[0]; b2 = np.linalg.lstsq(X2, a[:, 0], rcond=None)[0]
    out = dict(n=n, b_conv_alone=b1[1], b_spread=b2[1], b_conv_with_spread=b2[2],
               rho_rsa_spread=spearmanr(a[:, 0], a[:, 1]).correlation, rho_rsa_conv=spearmanr(a[:, 0], a[:, 2]).correlation,
               rho_spread_conv=spearmanr(a[:, 1], a[:, 2]).correlation)
    out = {k: float(v) for k, v in out.items()}
    os.makedirs(os.path.join(ROOT, "runs", "p2-tin-convention"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "runs", "p2-tin-convention", "spread.json"), "w"), indent=1)
    for k, v in out.items(): print(f"{k:22s} {v:+.3f}")
    print("n_conv keeps >= half:", abs(out["b_conv_with_spread"]) >= 0.5 * abs(out["b_conv_alone"]))


if __name__ == "__main__":
    main()
