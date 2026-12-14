"""GC-1: permutation null-calibration audit of the vision-language geometry claims (H-027, H-028, H-056/G5).
FINDINGS 2026-12-14 "Expectations: GC-1". Calibration as in Gröger et al. (ICML 2026); helpers in lab/calib.py.

Per (vision model, LM) cell, at LM depth 0.5 (and max over layers >= 1, aggregation-aware): RSA, partial RSA vs
vit-rand, linear CKA, mKNN k in {1,3,5,10}; for image sets with many images per class, I2C (image -> class kNN overlap,
many images to one word). Each metric is calibrated against K permutations of the item correspondence. The permutation
is applied to the vision side (and its vit-rand control) identically across all LM layers.
Same-modality ceilings: LM<->LM (5 trained LMs, depth 0.5) and dinov2s<->vit-sup.

    python3 -m experiments.p2_geo_calib --data g1 --split test      # needs cache/vision_v1, cache/vision_words_v1
    python3 -m experiments.p2_geo_calib --data flags --split test   # needs cache/flags_v1, cache/flags_words_v1
    python3 -m experiments.p2_geo_calib --data tin                  # needs cache/vision_tin_v1, cache/vision_tin_words_v1
"""
import argparse
import itertools
import json
import os

import numpy as np
from scipy.stats import rankdata

from lab.calib import calibrate, holm
from lab.extract import load_cache
from lab.runs import Logger, dump

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TRAINED = ["qwen0.5b", "qwen1.5b", "qwen3b", "smollm1.7b", "olmo1b"]
LMS = TRAINED + ["rand:qwen1.5b"]
VIS = ["dinov2s", "vit-sup", "clip-vis", "vit-rand"]
KS = (1, 3, 5, 10)


# ---------- per-matrix precomputation (so permutations only re-index) ----------
def _unit(X):
    X = X - X.mean(0)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def prep(X):
    """Everything the metrics need from one representation of n items."""
    U = _unit(X); D = 1 - U @ U.T
    n = len(D); iu = np.triu_indices(n, 1)
    R = np.zeros((n, n)); R[iu] = rankdata(D[iu]); R = R + R.T          # rank matrix of the RDM
    Xc = X - X.mean(0); G = Xc @ Xc.T; H = np.eye(n) - 1.0 / n; G = H @ G @ H
    Dn = D.copy(); np.fill_diagonal(Dn, np.inf)
    order = np.argsort(Dn, axis=1, kind="stable")
    NB = {k: np.zeros((n, n), bool) for k in KS}
    for k in KS:
        np.put_along_axis(NB[k], order[:, :k], True, axis=1)
    return dict(D=D, R=R, G=G / np.linalg.norm(G), NB=NB, n=n, iu=iu)


def vperm(v, p, vz=None):
    """Vision-side quantities with items permuted by p (vit-rand control permuted identically)."""
    iu = v["iu"]; ix = np.ix_(p, p)
    out = dict(rv=v["R"][ix][iu], G=v["G"][ix], NB={k: v["NB"][k][ix] for k in KS}, n=v["n"])
    if vz is not None:
        rz = vz["R"][ix][iu]
        A = np.c_[np.ones_like(rz), rz]
        out["A"], out["pinv"] = A, np.linalg.pinv(A)
        out["ex"] = out["rv"] - A @ (out["pinv"] @ out["rv"])
    return out


def metrics(vp, l):
    """Metrics between permuted vision quantities vp and LM prep l."""
    rv, rl = vp["rv"], l["R"][l["iu"]]
    a, b = rv - rv.mean(), rl - rl.mean()
    out = dict(rsa=float(a @ b / np.sqrt((a @ a) * (b @ b))))
    if "ex" in vp:
        ex, ey = vp["ex"], rl - vp["A"] @ (vp["pinv"] @ rl)
        out["partial"] = float(ex @ ey / np.sqrt((ex @ ex) * (ey @ ey)))
    out["cka"] = float((vp["G"] * l["G"]).sum())
    for k in KS:
        out[f"mknn{k}"] = float((vp["NB"][k] & l["NB"][k]).sum() / (l["n"] * k))
    return out


def calib_cell(v, Ls, perms, vz=None, mid=None, i2c=None):
    """v: vision prep; Ls: list of LM preps per layer (index = layer); mid: pre-registered layer.
    Returns calibrated metrics at mid and aggregation-aware max over layers >= 1."""
    ident = np.arange(v["n"])
    vi = vperm(v, ident, vz)
    obs = [metrics(vi, l) for l in Ls]
    nulls = []
    for p in perms:
        vp = vperm(v, p, vz)
        nulls.append([metrics(vp, l) for l in Ls])
    res = {}
    for key in obs[mid]:
        res[key] = calibrate(obs[mid][key], [nl[mid][key] for nl in nulls])
        mx = max(o[key] for o in obs[1:])
        res[key + "_max"] = calibrate(mx, [max(x[key] for x in nl[1:]) for nl in nulls])
        res[key + "_max"]["layer"] = int(1 + np.argmax([o[key] for o in obs[1:]]))
    if i2c is not None:
        Vcount, k = i2c
        lm = Ls[mid]["NB"][k]
        f = lambda p: float((Vcount * lm[np.ix_(np.argsort(p), np.argsort(p))]).sum() / (Vcount.sum()))
        # Vcount rows/cols are vision classes; permuting the vision side by p == permuting the LM side by p^-1
        res["i2c"] = calibrate(f(ident), [f(p) for p in perms])
    return res


def i2c_counts(E, labels, cls, k=5):
    """Vision side of I2C: for each image, its top-k other classes by cosine to the class prototype computed from the
    other half of that class's images. Returns a (n_cls x n_cls) count matrix: row = image's class."""
    pos = {c: np.where(labels == c)[0] for c in cls}
    halves = {c: (pos[c][: len(pos[c]) // 2], pos[c][len(pos[c]) // 2:]) for c in cls}
    mu = E[np.concatenate([pos[c] for c in cls])].mean(0)
    n = len(cls); C = np.zeros((n, n))
    for h in (0, 1):
        P = np.array([E[halves[c][1 - h]].mean(0) for c in cls]) - mu
        P /= np.linalg.norm(P, axis=1, keepdims=True)
        for i, c in enumerate(cls):
            Q = E[halves[c][h]] - mu; Q /= np.linalg.norm(Q, axis=1, keepdims=True)
            S = Q @ P.T; S[:, i] = -np.inf
            top = np.argsort(-S, axis=1)[:, :k]
            for row in top:
                C[i, row] += 1
    return C


# ---------- data ----------
def load_lm(wcache, m, idx):
    X, _ = load_cache(os.path.join(wcache, m.replace(":", "_")), "subj")
    return X[:, idx].astype(np.float64)


def data_g1(sp):
    from experiments.p2_vision import VCACHE, WCACHE, images_meta, protos
    from lab.data.vision import split
    _, labels, f2c = images_meta()
    assign = split(f2c, seed=0)
    cls = [c for c in range(100) if assign[c] == sp]
    V, I2C = {}, {}
    for v in VIS:
        E = np.load(os.path.join(VCACHE, f"{v}.npz"))["cls"].astype(np.float64)
        V[v] = protos(E, labels, cls); I2C[v] = i2c_counts(E, labels, cls)
    return V, {m: load_lm(WCACHE, m, cls) for m in LMS}, I2C


def data_flags(sp):
    from experiments.p2_flags import VCACHE, WCACHE
    from lab.data.flags import countries
    C = countries(); idx = [i for i, x in enumerate(C) if x["split"] == sp]
    V = {v: np.load(os.path.join(VCACHE, f"{v}.npz"))["cls"][idx].astype(np.float64) for v in VIS}
    return V, {m: load_lm(WCACHE, m, idx) for m in LMS}, None


def data_tin():
    from experiments.p2_tin_convention import CLASSES, VC, WC
    from experiments.p2_vision import protos
    labels = np.array(json.load(open(os.path.join(VC, "labels.json"))))
    allidx = list(range(len(CLASSES)))
    V, I2C = {}, {}
    for v in VIS:
        E = np.load(os.path.join(VC, f"{v}.npz"))["cls"].astype(np.float64)
        V[v] = protos(E, labels, allidx); I2C[v] = (E, labels)
    return V, {m: load_lm(WC, m, allidx) for m in LMS}, I2C


# ---------- analyses ----------
def cross_cells(V, W, I2C, perms, log, max_layers=True):
    vz = prep(V["vit-rand"]); out = {}
    for m in LMS:
        L = W[m].shape[0] - 1; mid = int(round(0.5 * L))
        layers = range(L + 1) if max_layers else [mid]
        Ls = {l: prep(W[m][l]) for l in layers}
        Ls_list = [Ls.get(l, Ls[mid]) for l in range(L + 1)] if max_layers else None
        for v in VIS:
            pv = prep(V[v])
            ctrl = vz if v != "vit-rand" else None
            i2c = (I2C[v], 5) if I2C is not None else None
            if max_layers:
                r = calib_cell(pv, Ls_list, perms, ctrl, mid, i2c)
            else:
                r = calib_cell(pv, [Ls[mid], Ls[mid]], perms, ctrl, 1, i2c)
            r["mid_layer"], r["L"] = mid, L
            out[f"{v}|{m}"] = r
            log(f"[gc1] {v} x {m}: rsa {r['rsa']['s']:+.3f} cal {r['rsa']['s_cal']:.3f} p {r['rsa']['p']:.3f} | "
                f"cka {r['cka']['s']:.3f} cal {r['cka']['s_cal']:.3f} | mknn5 {r['mknn5']['s']:.3f} cal {r['mknn5']['s_cal']:.3f}"
                + (f" | i2c {r['i2c']['s']:.3f} cal {r['i2c']['s_cal']:.3f}" if 'i2c' in r else ""))
    return out


def ceilings(V, W, perms, log):
    out = {}
    mids = {m: prep(W[m][int(round(0.5 * (W[m].shape[0] - 1)))]) for m in TRAINED}
    for a, b in itertools.combinations(TRAINED, 2):
        r = calib_cell(mids[a], [mids[b], mids[b]], perms, None, 1)
        out[f"lm|{a}|{b}"] = {k: r[k] for k in r if not k.endswith("_max")}
    for a, b in (("dinov2s", "vit-sup"), ("dinov2s", "clip-vis"), ("vit-sup", "clip-vis")):
        pa, pb = prep(V[a]), prep(V[b])
        r = calib_cell(pa, [pb, pb], perms, None, 1)
        out[f"vis|{a}|{b}"] = {k: r[k] for k in r if not k.endswith("_max")}
    for k, r in out.items():
        log(f"[gc1] ceiling {k}: rsa cal {r['rsa']['s_cal']:.3f} cka cal {r['cka']['s_cal']:.3f} mknn5 cal {r['mknn5']['s_cal']:.3f}")
    return out


def summarise(cells, ceil):
    io = [f"{v}|{m}" for v in ("dinov2s", "vit-sup") for m in TRAINED]
    s = {}
    for key in ["rsa", "partial", "cka", "mknn5", "i2c", "rsa_max", "cka_max", "mknn5_max"]:
        if key not in cells[io[0]]:
            continue
        ps = [cells[c][key]["p"] for c in io]
        s[key] = dict(holm_sig=int(np.sum(holm(ps) < 0.05)), mean_s=float(np.mean([cells[c][key]["s"] for c in io])),
                      mean_cal=float(np.mean([cells[c][key]["s_cal"] for c in io])))
    for key in ("rsa", "cka", "mknn5"):
        lm = np.mean([r[key]["s_cal"] for k, r in ceil.items() if k.startswith("lm|")])
        vv = ceil["vis|dinov2s|vit-sup"][key]["s_cal"]
        den = np.sqrt(lm * vv)
        s[f"ceiling_{key}"] = dict(lm=float(lm), vis=float(vv),
                                   frac=[float(cells[c][key]["s_cal"] / den) if den > 0 else None for c in io])
    s["rand_lm_rsa_cal"] = {v: cells[f"{v}|rand:qwen1.5b"]["rsa"]["s_cal"] for v in VIS}
    s["c_rsa_gt_rand"] = int(sum(cells[f"{v}|{m}"]["rsa"]["s_cal"] > cells[f"{v}|rand:qwen1.5b"]["rsa"]["s_cal"]
                                 for v in ("dinov2s", "vit-sup") for m in TRAINED))
    s["clip_partial_cal"] = [cells[f"clip-vis|{m}"]["partial"]["s_cal"] for m in TRAINED]
    s["image_only_partial_cal"] = float(np.mean([cells[c]["partial"]["s_cal"] for c in io]))
    return s


def tin_groups(V, W, I2C, log, n_perm, n_draw=20, seed=0):
    from experiments.p2_tin_convention import CLASSES
    from lab.data.tinyimagenet import GROUPS
    rng = np.random.default_rng(seed)
    base = {g: [CLASSES.index(c) for c in cs] for g, cs in GROUPS.items()}
    draws = {"convention": [base["convention"]]}
    for g in ("natural", "functional"):
        draws[g] = [sorted(rng.choice(base[g], 16, replace=False).tolist()) for _ in range(n_draw)]
    perms = [rng.permutation(16) for _ in range(n_perm)]
    out = {}
    for g, D in draws.items():
        for v in ("dinov2s", "vit-sup", "clip-vis"):
            for m in TRAINED:
                mid = int(round(0.5 * (W[m].shape[0] - 1)))
                acc = {}
                for ks in D:
                    pv, pl, pz = prep(V[v][ks]), prep(W[m][mid][ks]), prep(V["vit-rand"][ks])
                    E, lab = I2C[v]
                    sel = np.isin(lab, ks); remap = {c: j for j, c in enumerate(ks)}
                    C = i2c_counts(E[sel], np.array([remap[c] for c in lab[sel]]), list(range(16)))
                    r = calib_cell(pv, [pl, pl], perms, pz, 1, (C, 5))
                    for key in ("rsa", "partial", "cka", "mknn5", "i2c"):
                        acc.setdefault(key, []).append(r[key]["s_cal"])
                out[f"{g}|{v}|{m}"] = {k: float(np.mean(x)) for k, x in acc.items()}
        log(f"[gc1] tin group {g} done")
    summ = {}
    for key in ("rsa", "partial", "cka", "mknn5", "i2c"):
        for g in draws:
            summ[f"{g}|{key}"] = float(np.mean([out[f"{g}|{v}|{m}"][key] for v in ("dinov2s", "vit-sup") for m in TRAINED]))
        summ[f"nat_minus_conv|{key}"] = summ[f"natural|{key}"] - summ[f"convention|{key}"]
    return out, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["g1", "flags", "tin"], required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n_perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run = os.path.join(ROOT, "runs", "p2-geo-calib"); os.makedirs(run, exist_ok=True)
    log = Logger(os.path.join(run, f"log_{a.data}.txt"))
    rng = np.random.default_rng(a.seed)
    if a.data == "tin":
        V, W, I2C = data_tin()
        cells, summ = tin_groups(V, W, I2C, log, n_perm=a.n_perm)
        res = dict(data="tin", n_perm=a.n_perm, cells=cells, summary=summ)
        log(f"[gc1] tin summary {json.dumps(summ)}")
        dump(res, os.path.join(run, "results_tin.json")); return
    V, W, I2C = data_g1(a.split) if a.data == "g1" else data_flags(a.split)
    n = len(V["dinov2s"])
    perms = [rng.permutation(n) for _ in range(a.n_perm)]
    log(f"[gc1] {a.data} {a.split}: n={n} items, K={a.n_perm}")
    cells = cross_cells(V, W, I2C, perms, log)
    ceil = ceilings(V, W, perms, log)
    summ = summarise(cells, ceil)
    log(f"[gc1] summary {json.dumps(summ)}")
    dump(dict(data=a.data, split=a.split, n=n, n_perm=a.n_perm, cells=cells, ceilings=ceil, summary=summ),
         os.path.join(run, f"results_{a.data}_{a.split}.json"))


if __name__ == "__main__":
    main()
