"""G3: do image-only vision models and language models organise RELATIONS alike? (D-026, D-027)

Stimuli: lab/data/relations.py. Two objects in 8 pair relations (above/below/left/right, on/under = contact,
bigger/smaller) plus a container block (inside/beside the jar). Sentences describe the same scenes.

Representations
  vision: CLS and mean-patch of dinov2s, vit-sup, vit-rand, and clip-vis (analysed separately: it saw text);
          'pixels' = 32x32 grayscale image (low-level layout baseline); features averaged over 2 position jitters.
  LMs:    last-token state of the sentence at 50% depth, averaged over 2 templates; rand:qwen1.5b is the floor.
  Relation vector = scene vector minus the mean over that pair's relations (removes object identity).

Levels (D-026)
  G  geometry: relation-prototype RDM (8x8, cosine) vision vs LM, Spearman; partial vs the pixel RDM;
     per-pair RSA averaged over unseen-object pairs, with a relation-label permutation null.
  S  decodability: within-modality 8-way logistic probe fit on fit-object pairs, tested on unseen-object pairs.
  F  generalising alignment: ridge map vision -> LM fit on fit pairs with ONE relation left out; for unseen-object
     pairs, the held-out relation's vision vector is mapped and must retrieve that pair's LM vector of the same
     relation among its 8 (chance 1/8). A consistent code alone cannot pass this: it needs shared organisation.
     Reported per relation and averaged; the jar block (2 relations) is too small for this and is reported at S only.

    python3 -m experiments.p2_relations extract-vision   # Mac
    python3 -m experiments.p2_relations extract-lm
    python3 -m experiments.p2_relations analyse --split explore
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

from lab.data.relations import JAR_RELS, PAIR_RELS, render, stimuli
from lab.extract import extract, load_cache
from lab.runs import Logger, dump

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VCACHE = os.path.join(ROOT, "cache", "relations_v1")
WCACHE = os.path.join(ROOT, "cache", "relations_words_v1")
VISION = {"dinov2s": "facebook/dinov2-small", "vit-sup": "google/vit-base-patch16-224",
          "clip-vis": "openai/clip-vit-base-patch32", "vit-rand": "google/vit-base-patch16-224"}
LMS = ["qwen1.5b", "qwen3b", "smollm1.7b", "olmo1b", "rand:qwen1.5b"]


@torch.no_grad()
def extract_vision(name, imgs, log, bs=32):
    from transformers import AutoImageProcessor, AutoModel, CLIPVisionModel, ViTConfig, ViTModel
    out = os.path.join(VCACHE, f"{name}.npz")
    if os.path.exists(out):
        return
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
    os.makedirs(VCACHE, exist_ok=True)
    np.savez(out, cls=np.concatenate(cls), mean=np.concatenate(mean))
    log(f"[relations] {name}: {len(imgs)} scenes")


def lm_facts(S):
    """One fact per (scene, template); dedupe of jitters happens at analysis (same sentence, same state)."""
    out = []
    for s in S:
        for t, sent in enumerate(s["sentences"]):
            out.append(dict(id=len(out), row_id=f"{s['id']}|{t}", prompt=sent,
                            subj_start=sent.rindex(s["y"]), subj_end=len(sent), answer="."))
    return out


# ---------------------------------------------------------------------------------------------- analysis
def cosd(X):
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return 1 - X @ X.T


def tri(D):
    return D[np.triu_indices(len(D), 1)]


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def ridge(X, Y, lam=1.0):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    G = Xc.T @ Xc
    W = np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), Xc.T @ Yc)
    return lambda Z: (Z - mx) @ W + my


def scene_table(S, feats):
    """feats [n_scenes, d] -> dict pair -> {rel: vector averaged over jitters}."""
    T = {}
    for k, s in enumerate(S):
        T.setdefault(s["pair"], {}).setdefault(s["rel"], []).append(feats[k])
    return {p: {r: np.mean(v, 0) for r, v in d.items()} for p, d in T.items()}


def rel_vectors(T, pairs, rels):
    """[n_pairs, n_rels, d] centred within pair."""
    A = np.stack([np.stack([T[p][r] for r in rels]) for p in pairs]).astype(np.float64)
    return A - A.mean(1, keepdims=True)


def load_feats(S, log):
    F = {}
    for v in VISION:
        z = np.load(os.path.join(VCACHE, f"{v}.npz"))
        for tok in ("cls", "mean"):
            F[f"{v}|{tok}"] = z[tok].astype(np.float64)
    F["pixels"] = np.load(os.path.join(VCACHE, "pixels.npz"))["x"].astype(np.float64)
    for m in LMS:
        X, meta = load_cache(os.path.join(WCACHE, m.replace(":", "_")), "subj")
        L = X.shape[0] - 1; h = X[int(round(0.5 * L))].astype(np.float64)  # [n_facts, d], facts = scene x template
        F[m] = h.reshape(len(S), 2, -1).mean(1)
    return F


def analyse(sp, log, n_perm=1000, seed=0):
    S = stimuli()
    F = load_feats(S, log)
    pairs_fit = sorted({s["pair"] for s in S if s["split"] == "fit" and s["y"] != "jar"})
    pairs_te = sorted({s["pair"] for s in S if s["split"] == sp and s["y"] != "jar"})
    jar_fit = sorted({s["pair"] for s in S if s["split"] == "fit" and s["y"] == "jar"})
    jar_te = sorted({s["pair"] for s in S if s["split"] == sp and s["y"] == "jar"})
    R = {k: (rel_vectors(scene_table(S, X), pairs_fit, PAIR_RELS), rel_vectors(scene_table(S, X), pairs_te, PAIR_RELS),
             rel_vectors(scene_table(S, X), jar_fit, JAR_RELS), rel_vectors(scene_table(S, X), jar_te, JAR_RELS))
         for k, X in F.items()}
    rng = np.random.default_rng(seed)
    nR = len(PAIR_RELS)
    res = dict(split=sp, n_pairs_test=len(pairs_te), n_pairs_fit=len(pairs_fit), G={}, S={}, F={}, F_rel={})
    srcs = [k for k in F if k not in LMS]
    # ---- S: within-modality decodability on unseen-object pairs (8-way and jar 2-way)
    from sklearn.linear_model import LogisticRegression
    for k in F:
        a, b, ja, jb = R[k]
        y_fit, y_te = np.tile(np.arange(nR), len(pairs_fit)), np.tile(np.arange(nR), len(pairs_te))
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(a.reshape(-1, a.shape[-1]), y_fit)
        pred = clf.predict(b.reshape(-1, b.shape[-1]))
        acc = {PAIR_RELS[r]: float((pred[y_te == r] == r).mean()) for r in range(nR)}
        cj = LogisticRegression(C=1.0, max_iter=3000).fit(ja.reshape(-1, ja.shape[-1]), np.tile([0, 1], len(jar_fit)))
        accj = float((cj.predict(jb.reshape(-1, jb.shape[-1])) == np.tile([0, 1], len(jar_te))).mean())
        res["S"][k] = dict(acc8=float((pred == y_te).mean()), per_rel=acc, jar=accj)
    # ---- G: prototype RSA and per-pair RSA (vision source vs LM), partial vs pixels
    Dpix = cosd(R["pixels"][1].mean(0))
    for v in srcs:
        for m in LMS:
            Dv, Dm = cosd(R[v][1].mean(0)), cosd(R[m][1].mean(0))
            proto = float(spearmanr(tri(Dv), tri(Dm)).correlation)
            part = partial_spearman(tri(Dv), tri(Dm), tri(Dpix)) if v != "pixels" else None
            per = np.array([spearmanr(tri(cosd(R[v][1][i])), tri(cosd(R[m][1][i]))).correlation for i in range(len(pairs_te))])
            obs = float(np.nanmean(per))
            null = []
            for _ in range(n_perm // 10):  # per-pair label permutation null (100 draws; per-pair RSA is costly)
                vals = []
                for i in range(len(pairs_te)):
                    pmt = rng.permutation(nR); Dm_i = cosd(R[m][1][i])[np.ix_(pmt, pmt)]
                    vals.append(spearmanr(tri(cosd(R[v][1][i])), tri(Dm_i)).correlation)
                null.append(np.nanmean(vals))
            res["G"][f"{v}~{m}"] = dict(proto=proto, proto_partial_pixels=part, per_pair=obs,
                                        per_pair_p=float((np.sum(np.array(null) >= obs) + 1) / (len(null) + 1)))
    # ---- F: leave-one-relation-out generalising alignment, vision -> LM and LM -> vision
    for v in srcs:
        for m in LMS:
            for direction, (src, dst) in (("v2l", (v, m)), ("l2v", (m, v))):
                a_s, b_s = R[src][0], R[src][1]; a_d, b_d = R[dst][0], R[dst][1]
                hits = {}
                for r in range(nR):
                    keep = [q for q in range(nR) if q != r]
                    M = ridge(a_s[:, keep].reshape(-1, a_s.shape[-1]), a_d[:, keep].reshape(-1, a_d.shape[-1]))
                    pred = M(b_s[:, r])  # [n_test_pairs, d_dst]
                    ok = []
                    for i in range(len(pairs_te)):
                        sim = (b_d[i] @ pred[i]) / (np.linalg.norm(b_d[i], axis=1) * np.linalg.norm(pred[i]) + 1e-12)
                        ok.append(int(np.argmax(sim) == r))
                    hits[PAIR_RELS[r]] = float(np.mean(ok))
                res["F"][f"{v}~{m}|{direction}"] = float(np.mean(list(hits.values())))
                res["F_rel"][f"{v}~{m}|{direction}"] = hits
    log(f"[relations] analysed {sp}: {len(pairs_te)} unseen-object pairs")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["extract-vision", "extract-lm", "analyse", "sheet"])
    ap.add_argument("--split", default="explore")
    a = ap.parse_args()
    run = os.path.join(ROOT, "runs", "p2-relations"); os.makedirs(run, exist_ok=True)
    log = Logger(os.path.join(run, "log.txt"))
    S = stimuli()
    if a.what == "extract-vision":
        imgs = [render(s) for s in S]
        log(f"[relations] rendered {len(imgs)} scenes")
        os.makedirs(VCACHE, exist_ok=True)
        px = np.stack([np.asarray(im.convert("L").resize((32, 32)), dtype=np.float32).ravel() / 255 for im in imgs])
        np.savez(os.path.join(VCACHE, "pixels.npz"), x=px)
        for v in VISION:
            extract_vision(v, imgs, log)
        log("[relations] vision extract done")
    elif a.what == "extract-lm":
        for m in LMS:
            extract(m, lm_facts(S), os.path.join(WCACHE, m.replace(":", "_")), batch_size=64, log=log)
        log("[relations] lm extract done")
    elif a.what == "sheet":
        from PIL import Image
        pick = [s for s in S if s["jitter"] == 0][:80:8]
        sheet = Image.new("RGB", (224 * 5, 224 * 2), "white")
        for i, s in enumerate(pick[:10]):
            sheet.paste(render(s), (224 * (i % 5), 224 * (i // 5)))
        sheet.save(os.path.join(run, "contact_sheet.png"))
    else:
        dump(analyse(a.split, log), os.path.join(run, f"results_{a.split}.json"))


if __name__ == "__main__":
    main()
