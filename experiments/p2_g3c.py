"""G3c / H-033 redesign (docs/h033_redesign.md): relational correspondence vs stimulus-induced structure.

    python3 -m experiments.p2_g3c render     # object + box-only scenes -> vision features, pixels, descriptors
    python3 -m experiments.p2_g3c lm         # sentence states, 4 LMs + random-init floor, depth 0.5, last token
    python3 -m experiments.p2_g3c analyse --split explore|confirm

Statistic (per cell = vision feature -> LM): leave-two-relations-out 2v2 with within-pair centring (as G3b/GC-1b,
experiments.p2_relations_calib.Folds), mean over a fixed seeded subset of 40 of the 120 relation pairs (FOLD_SEED),
LM targets projected to 256 PCs fit on fit pairs (cost; fixed before results). The full-120 observed mean is reported.
Nulls (destination relation labels permuted consistently for fit and test pairs):
  label   uniformly random permutations of the 16 labels
  layout  permutations that keep the 16x16 layout-descriptor RDM nearly fixed (Spearman >= 0.9), sampled uniformly
          by a swap random walk restricted to that set (thinned); the number of distinct such permutations is reported
Box-only: the same statistic from box-only renders of the same scenes. Partial RSA: relation-prototype RDMs (test
pairs) vision vs LM, partial Spearman controlling for the layout RDM.
"""
import argparse
import itertools
import json
import os

import numpy as np
import torch

from experiments.p2_relations_calib import Folds
from lab.calib import calibrate, holm, partial_rsa, rsa
from lab.data import relations16 as R16
from lab.data.relations import object_split
from lab.extract import extract, load_cache
from lab.runs import Logger, dump

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VCACHE = os.path.join(ROOT, "cache", "g3c_v1")
WCACHE = os.path.join(ROOT, "cache", "g3c_words_v1")
RUN = os.path.join(ROOT, "runs", "p2-g3c")
VISION = {"dinov2s": "facebook/dinov2-small", "vit-sup": "google/vit-base-patch16-224",
          "vit-rand": "google/vit-base-patch16-224", "clip-vis": "openai/clip-vit-base-patch32"}
LMS = ["qwen1.5b", "qwen3b", "smollm1.7b", "olmo1b", "rand:qwen1.5b"]
TR = ["qwen1.5b", "qwen3b", "smollm1.7b", "olmo1b"]
IMG = ["dinov2s|cls", "dinov2s|mean", "vit-sup|cls", "vit-sup|mean"]
FLOORS = ["pixels", "pixels-rgb", "vit-rand|cls", "vit-rand|mean"]
CLIP = ["clip-vis|cls", "clip-vis|mean"]
N_PC, N_FOLD, FOLD_SEED, RHO_MIN = 256, 40, 1234, 0.9


@torch.no_grad()
def vis_feats(name, imgs, bs=32):
    from transformers import AutoImageProcessor, AutoModel, CLIPVisionModel, ViTConfig, ViTModel
    hf = VISION[name]
    proc = AutoImageProcessor.from_pretrained(hf)
    if name == "clip-vis":
        model = CLIPVisionModel.from_pretrained(hf)
    elif name == "vit-rand":
        torch.manual_seed(0); model = ViTModel(ViTConfig.from_pretrained(hf), add_pooling_layer=False)
    elif name == "vit-sup":
        model = ViTModel.from_pretrained(hf, add_pooling_layer=False)
    else:
        model = AutoModel.from_pretrained(hf)
    model.eval()
    cls, mean = [], []
    for i in range(0, len(imgs), bs):
        x = proc(images=imgs[i:i + bs], return_tensors="pt")
        o = model(pixel_values=x["pixel_values"]); h = o.last_hidden_state
        cls.append((o.pooler_output if name == "clip-vis" else h[:, 0]).float().numpy())
        mean.append(h[:, 1:].mean(1).float().numpy())
    return np.concatenate(cls), np.concatenate(mean)


def do_render(log):
    S = R16.stimuli()
    sp = object_split(); pool = {k: sorted(n for n, v in sp.items() if v == k) for k in ("fit", "explore", "confirm")}
    os.makedirs(VCACHE, exist_ok=True)
    for mode in ("obj", "box"):
        done = all(os.path.exists(os.path.join(VCACHE, f"{mode}_{v}.npz")) for v in VISION)
        if done:
            continue
        out = [R16.render(s, distractors=pool[s["split"]], box_only=(mode == "box")) for s in S]
        imgs = [o[0] for o in out]
        if mode == "obj":
            json.dump([o[1] for o in out], open(os.path.join(VCACHE, "desc.json"), "w"))
        log(f"[g3c] rendered {len(imgs)} {mode} scenes")
        np.savez(os.path.join(VCACHE, f"{mode}_pixels.npz"),
                 g=np.stack([np.asarray(im.convert("L").resize((32, 32)), dtype=np.float32).ravel() / 255 for im in imgs]),
                 c=np.stack([np.asarray(im.resize((32, 32)), dtype=np.float32).ravel() / 255 for im in imgs]))
        for v in VISION:
            p = os.path.join(VCACHE, f"{mode}_{v}.npz")
            if os.path.exists(p):
                continue
            c, m = vis_feats(v, imgs)
            np.savez(p, cls=c, mean=m); log(f"[g3c] {mode} {v} done")


def lm_facts(S):
    U, seen = [], set()
    for s in S:
        k = (s["pair"], s["rel"])
        if k in seen:
            continue
        seen.add(k)
        for t, sent in enumerate(s["sentences"]):
            U.append(dict(id=len(U), row_id=f"{s['pair']}|{s['rel']}|{t}", prompt=sent,
                          subj_start=sent.rindex(s["y"]), subj_end=len(sent), answer="."))
    return U


def do_lm(log):
    S = R16.stimuli()
    for m in LMS:
        extract(m, lm_facts(S), os.path.join(WCACHE, m.replace(":", "_")), batch_size=64, log=log)


# ------------------------------------------------------------------------------------------------- analysis
def load_all(S):
    F = {}
    for mode in ("obj", "box"):
        for v in VISION:
            z = np.load(os.path.join(VCACHE, f"{mode}_{v}.npz"))
            for tok in ("cls", "mean"):
                F[f"{mode}:{v}|{tok}"] = z[tok].astype(np.float64)
        z = np.load(os.path.join(VCACHE, f"{mode}_pixels.npz"))
        F[f"{mode}:pixels"], F[f"{mode}:pixels-rgb"] = z["g"].astype(np.float64), z["c"].astype(np.float64)
    facts = lm_facts(S)
    key = {f["row_id"]: f["id"] for f in facts}
    for m in LMS:
        X, _ = load_cache(os.path.join(WCACHE, m.replace(":", "_")), "subj")
        h = X[int(round(0.5 * (X.shape[0] - 1)))].astype(np.float64)
        F[m] = np.stack([(h[key[f"{s['pair']}|{s['rel']}|0"]] + h[key[f"{s['pair']}|{s['rel']}|1"]]) / 2 for s in S])
    return F


def table(S, X, split):
    T = {}
    for k, s in enumerate(S):
        if s["split"] == split:
            T.setdefault(s["pair"], {}).setdefault(s["rel"], []).append(X[k])
    pairs = sorted(T)
    return np.stack([np.stack([np.mean(T[p][r], 0) for r in R16.RELS]) for p in pairs])  # [pairs, 16, d]


def layout_rdm(S, desc):
    D = np.array([[d[k] for k in R16.DESC] for d in desc], float)
    M = np.stack([D[[i for i, s in enumerate(S) if s["split"] == "fit" and s["rel"] == r]].mean(0) for r in R16.RELS])
    M = (M - M.mean(0)) / (M.std(0) + 1e-12)
    return np.sqrt(((M[:, None] - M[None]) ** 2).sum(-1)), M


def layout_perms(L, K, rng, steps_per=50, burn=5000):
    from scipy.stats import spearmanr
    iu = np.triu_indices(len(L), 1); base = L[iu]
    ok = lambda p: spearmanr(base, L[np.ix_(p, p)][iu])[0] >= RHO_MIN  # noqa: E731
    p = np.arange(len(L)); out, seen = [], set()
    for t in range(burn + K * steps_per):
        i, j = rng.choice(len(L), 2, replace=False); q = p.copy(); q[[i, j]] = q[[j, i]]
        if ok(q):
            p = q
        seen.add(tuple(p))
        if t >= burn and (t - burn) % steps_per == 0:
            out.append(p.copy())
    return out, len(seen)


class SubFolds(Folds):
    def __init__(self, a_s, b_s, pairs, lam=1.0):  # Folds restricted to a fixed subset of relation pairs
        nR = a_s.shape[1]; self.nR = nR; self.f = {}
        for r1, r2 in pairs:
            keep = [q for q in range(nR) if q not in (r1, r2)]
            c = lambda A: A - A[:, keep].mean(1, keepdims=True)  # noqa: E731
            As, Bs = c(a_s), c(b_s)
            X = As[:, keep].reshape(-1, As.shape[-1]); mx = X.mean(0); Xc = X - mx
            G = Xc.T @ Xc
            P = np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), Xc.T)
            self.f[(r1, r2)] = (keep, (Bs[:, r1] - mx) @ P, (Bs[:, r2] - mx) @ P)


class FastSubFolds(SubFolds):
    """Exact, faster SubFolds.score for many destination permutations (added 2026-12-15 ~16:05 after profiling:
    ~1.2 s per score x ~84k scores). A permutation only reorders destination relations, so per fold the ridge
    predictions are sums of per-(position q, relation r) terms H[e, q, r] precomputed once per destination.
    Uses: P @ 1 = 0 (centred source design), so the destination mean term vanishes, and the pair-centred
    destination has zero mean over the kept relations. Must equal SubFolds.score (tests/test_g3c_fast.py)."""

    def prepare(self, a_d, b_d):
        self.pre = {}
        for (r1, r2), (keep, Q1, Q2) in self.f.items():
            nf = a_d.shape[0]
            ent = []
            for Q in (Q1, Q2):
                Qr = Q.reshape(Q.shape[0], nf, len(keep))  # [e, i, qpos]
                H = np.einsum("eiq,ird->eqrd", Qr, a_d)  # [e, 14, 16, d]
                U = np.einsum("ei,ird->erd", Qr.sum(2), a_d)  # [e, 16, d]
                ent.append((H, U, U.sum(1)))
            self.pre[(r1, r2)] = ent
        self.b_d = b_d

    def score(self, a_d, b_d, perm):
        perm = np.asarray(perm)
        cos = lambda x, y: np.sum(x * y, 1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1) + 1e-12)  # noqa: E731
        Bd = self.b_d[:, perm]
        out = {}
        for (r1, r2), (keep, _, _) in self.f.items():
            pk = perm[keep]
            preds = []
            for H, U, Ut in self.pre[(r1, r2)]:
                lin = H[:, np.arange(len(keep)), pk].sum(1)  # [e, d]
                m = (Ut - U[:, perm[r1]] - U[:, perm[r2]]) / len(keep)
                preds.append(lin - m)
            B_ = Bd - Bd[:, keep].mean(1, keepdims=True)
            t1, t2 = B_[:, r1], B_[:, r2]
            p1, p2 = preds
            out[(r1, r2)] = float(np.mean(cos(p1, t1) + cos(p2, t2) > cos(p1, t2) + cos(p2, t1)))
        return out


def protos(B):
    return (B - B.mean(1, keepdims=True)).mean(0)  # [16, d] relation prototypes, pair-centred


def do_analyse(split, log, K=500, seed=0):
    S = R16.stimuli()
    F = load_all(S)
    desc = json.load(open(os.path.join(VCACHE, "desc.json")))
    L, M = layout_rdm(S, desc)
    rng = np.random.default_rng(seed)
    allpairs = list(itertools.combinations(range(16), 2))
    sub = [allpairs[i] for i in np.random.default_rng(FOLD_SEED).permutation(len(allpairs))[:N_FOLD]]
    lab_perms = [rng.permutation(16) for _ in range(K)]
    lay_perms, n_lay = layout_perms(L, K, rng)
    n_lay_distinct = len({tuple(p) for p in lay_perms})
    log(f"[g3c] layout-matched permutations: {n_lay} distinct visited, {n_lay_distinct} distinct in the sample of {K}")
    tabs = {}
    for k, X in F.items():
        A, B = table(S, X, "fit"), table(S, X, split)
        if k in LMS:  # PCA of the LM side, fit on fit pairs
            Z = A.reshape(-1, A.shape[-1]); mu = Z.mean(0)
            V = np.linalg.svd(Z - mu, full_matrices=False)[2][:N_PC].T
            A, B = (A - mu) @ V, (B - mu) @ V
        tabs[k] = (A, B)
    ident = np.arange(16)
    mean_sub = lambda d: float(np.mean(list(d.values())))  # noqa: E731
    cells = {}
    srcs = [f"{m}:{v}" for m in ("obj", "box") for v in IMG + FLOORS + CLIP]
    for v in srcs:
        fo = FastSubFolds(*tabs[v], sub); fall = None
        for m in TR + ["rand:qwen1.5b"]:
            if m == "rand:qwen1.5b" and not v.startswith("obj:") or (m == "rand:qwen1.5b" and v.split(":")[1] not in IMG):
                continue
            fo.prepare(*tabs[m])
            obs = mean_sub(fo.score(*tabs[m], ident))
            c = dict(lab=calibrate(obs, [mean_sub(fo.score(*tabs[m], p)) for p in lab_perms]),
                     lay=calibrate(obs, [mean_sub(fo.score(*tabs[m], p)) for p in lay_perms]))
            if v.startswith("obj:") and v.split(":")[1] in IMG and m in TR:
                if fall is None:
                    fall = SubFolds(*tabs[v], allpairs)
                c["full120"] = mean_sub(fall.score(*tabs[m], ident))
                pv, pl = protos(tabs[v][1]), protos(tabs[m][1])
                from lab.calib import rdm
                c["rsa"] = rsa(rdm(pv), rdm(pl)); c["prsa_layout"] = partial_rsa(rdm(pv), rdm(pl), L)
            cells[f"{v}~{m}"] = c
            log(f"[g3c] {split} {v} -> {m}: 2v2 {obs:.3f} | label tau {c['lab']['tau']:.3f} p {c['lab']['p']:.4f} "
                f"| layout tau {c['lay']['tau']:.3f} p {c['lay']['p']:.4f}" + (f" | pRSA {c['prsa_layout']:+.3f}" if "prsa_layout" in c else ""))
    io = [f"obj:{v}~{m}" for v in IMG for m in TR]
    bo = [f"box:{v}~{m}" for v in IMG for m in TR]
    adj_lab, adj_lay = holm([cells[k]["lab"]["p"] for k in io]), holm([cells[k]["lay"]["p"] for k in io])
    diff = [cells[a]["lab"]["s"] - cells[b]["lab"]["s"] for a, b in zip(io, bo)]
    summ = dict(n_layout_perms_visited=n_lay, n_layout_perms_sampled=n_lay_distinct,
                holm_label=int(np.sum(adj_lab < 0.05)), holm_layout=int(np.sum(adj_lay < 0.05)),
                obj_mean=float(np.mean([cells[k]["lab"]["s"] for k in io])), box_mean=float(np.mean([cells[k]["lab"]["s"] for k in bo])),
                obj_minus_box_mean=float(np.mean(diff)), obj_minus_box=diff,
                prsa_pos=int(sum(cells[k]["prsa_layout"] > 0 for k in io)), prsa_mean=float(np.mean([cells[k]["prsa_layout"] for k in io])),
                floors_obj=float(np.mean([cells[f"obj:{v}~{m}"]["lab"]["s"] for v in FLOORS for m in TR])),
                clip_obj=float(np.mean([cells[f"obj:{v}~{m}"]["lab"]["s"] for v in CLIP for m in TR])),
                rand_lm=float(np.mean([cells[f"obj:{v}~rand:qwen1.5b"]["lab"]["s"] for v in IMG])),
                tau_label_mean=float(np.mean([cells[k]["lab"]["tau"] for k in io])),
                tau_layout_mean=float(np.mean([cells[k]["lay"]["tau"] for k in io])))
    summ["genuine"] = summ["holm_layout"] >= 8 and summ["obj_minus_box_mean"] >= 0.05 and summ["prsa_pos"] >= 12
    summ["stimulus_induced"] = (summ["holm_label"] >= 8 and summ["holm_layout"] < 8) or summ["obj_minus_box_mean"] < 0.02
    summ["underpowered_only"] = summ["holm_label"] >= 13 and summ["holm_layout"] >= 8
    log(f"[g3c] summary {json.dumps({k: v for k, v in summ.items() if k != 'obj_minus_box'})}")
    dump(dict(split=split, K=K, sub_pairs=sub, layout_M=M.tolist(), layout_rdm=L.tolist(), cells=cells, summary=summ),
         os.path.join(RUN, f"results_{split}.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["render", "lm", "analyse"])
    ap.add_argument("--split", default="explore")
    ap.add_argument("--K", type=int, default=500)
    a = ap.parse_args()
    os.makedirs(RUN, exist_ok=True); log = Logger(os.path.join(RUN, "log.txt"))
    {"render": lambda: do_render(log), "lm": lambda: do_lm(log), "analyse": lambda: do_analyse(a.split, log, a.K)}[a.what]()


if __name__ == "__main__":
    main()
