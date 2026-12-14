"""VR-1a (plan 15.6, D-036 item 5; FINDINGS 2026-12-14 VR-1a expectations, H-063): do image-only vision encoders bind
ROLE to an object, i.e. does an object's own patch features say "I am the top one", at matched absolute height?

Scenes: G3b renderer (render_v2: random position, scale, background, one distractor), vertical relations only
(above / below / on / under), 4 jitters, stimuli(n_jitter=4) restricted to those relations.
Images are fed at 224 px without resize or crop (so patch coordinates equal pixel coordinates / patch size).
Object vector: mean final-layer patch token over patches whose cell is >= 50% inside the object's box (at least the
patch containing the box centre). Two rows per scene (object x and object y); label = top role.
Identity removed: each row minus the mean over the same object name's rows in the same split.

Readout: logistic probe fit on 'fit'-object scenes, applied to unseen-object scenes ('explore' now; 'confirm' later,
one look). Location-blind score: AUROC computed WITHIN bins of the object's absolute vertical centre (8 equal-count
bins of the test rows), averaged over bins with >= 10 rows of each role, weighted by size.
Floors: vit-rand (position embeddings, no training), and 'coords' (the probe on the box's x, y, w, h only).
CLIP is reported separately (saw text).

    python3 -m experiments.p2_vision_roles extract      # per encoder, one at a time
    python3 -m experiments.p2_vision_roles analyse --split explore
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from lab.data.relations import object_split, render_v2, stimuli
from lab.runs import Logger, dump

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CACHE = os.path.join(ROOT, "cache", "vision_roles_v1")
RUN = os.path.join(ROOT, "runs", "p2-vision-roles")
VISION = {"dinov2s": ("facebook/dinov2-small", 14), "vit-sup": ("google/vit-base-patch16-224", 16),
          "vit-rand": ("google/vit-base-patch16-224", 16), "clip-vis": ("openai/clip-vit-base-patch32", 32)}
VERT = ("above", "below", "on", "under")


def scenes():
    S = [s for s in stimuli(n_jitter=4) if s["rel"] in VERT]
    spl = object_split(); pool = {k: sorted(n for n, v in spl.items() if v == k) for k in ("fit", "explore", "confirm")}
    return S, pool


def rows_meta(S, boxes):
    """Two rows per scene: object x then object y. Box order from render_v2 is [bottom, top]."""
    meta = []
    for s, (bot, top) in zip(S, boxes):
        x_top = s["rel"] in ("above", "on")
        for who in ("x", "y"):
            is_top = x_top if who == "x" else not x_top
            b = top if is_top else bot
            meta.append(dict(scene=s["id"], split=s["split"], obj=s[who], rel=s["rel"], top=int(is_top),
                             contact=int(s["rel"] in ("on", "under")), box=[float(v) for v in b]))
    return meta


def patch_mask(box, P, W=224):
    n = W // P; m = np.zeros((n, n), bool)
    x0, y0, x1, y1 = box
    for i in range(n):
        for j in range(n):
            cx0, cy0, cx1, cy1 = j * P, i * P, (j + 1) * P, (i + 1) * P
            ov = max(0, min(x1, cx1) - max(x0, cx0)) * max(0, min(y1, cy1) - max(y0, cy0))
            m[i, j] = ov >= 0.5 * P * P
    if not m.any():
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        m[min(n - 1, int(cy // P)), min(n - 1, int(cx // P))] = True
    return m.ravel()


@torch.no_grad()
def extract(name, imgs, meta, log, bs=32):
    from transformers import AutoImageProcessor, AutoModel, CLIPVisionModel, ViTConfig, ViTModel
    out = os.path.join(CACHE, f"{name}.npy")
    if os.path.exists(out):
        return
    hf, P = VISION[name]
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
    masks = [patch_mask(m["box"], P) for m in meta]
    feats = []
    for i in range(0, len(imgs), bs):
        x = proc(images=imgs[i:i + bs], return_tensors="pt", do_resize=False, do_center_crop=False)
        assert x["pixel_values"].shape[-1] == 224, x["pixel_values"].shape
        h = model(pixel_values=x["pixel_values"]).last_hidden_state[:, 1:].float().numpy()  # drop CLS
        assert h.shape[1] == (224 // P) ** 2, (name, h.shape)
        for k in range(h.shape[0]):
            for r in (0, 1):
                feats.append(h[k][masks[2 * (i + k) + r]].mean(0))
    os.makedirs(CACHE, exist_ok=True)
    np.save(out, np.stack(feats).astype(np.float32))
    log(f"[roles] {name}: {len(feats)} object rows")
    del model


def centre_by_object(X, meta, idx):
    X = X.copy()
    for o in {meta[i]["obj"] for i in idx}:
        k = [i for i in idx if meta[i]["obj"] == o]
        X[k] -= X[k].mean(0)
    return X


def binned_auroc(score, y, height, nb=8):
    from sklearn.metrics import roc_auc_score
    q = np.quantile(height, np.linspace(0, 1, nb + 1)); b = np.clip(np.searchsorted(q, height, side="right") - 1, 0, nb - 1)
    tot, wsum = 0.0, 0
    for k in range(nb):
        s = b == k
        if (y[s] == 1).sum() >= 10 and (y[s] == 0).sum() >= 10:
            tot += roc_auc_score(y[s], score[s]) * s.sum(); wsum += s.sum()
    return tot / wsum if wsum else float("nan"), int(wsum)


def probe_scores(Xf, yf, Xt, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    best = max((cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)), Xf, yf,
                                cv=4, scoring="roc_auc").mean(), C) for C in (0.001, 0.01, 0.1, 1.0))
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=best[1], max_iter=3000)).fit(Xf, yf)
    return clf.decision_function(Xt), best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["extract", "analyse"])
    ap.add_argument("--split", default="explore")
    ap.add_argument("--encoders", default="dinov2s,vit-sup,vit-rand,clip-vis")
    a = ap.parse_args()
    os.makedirs(RUN, exist_ok=True); log = Logger(os.path.join(RUN, "log.txt"))
    S, pool = scenes()
    mpath = os.path.join(CACHE, "meta.json")
    if a.what == "extract":
        import json
        out = [render_v2(s, distractors=pool[s["split"]], return_boxes=True) for s in S]
        imgs = [o[0] for o in out]; meta = rows_meta(S, [o[1] for o in out])
        os.makedirs(CACHE, exist_ok=True); json.dump(meta, open(mpath, "w"))
        log(f"[roles] rendered {len(imgs)} scenes, {len(meta)} object rows")
        for e in a.encoders.split(","):
            extract(e, imgs, meta, log)
        return
    import json
    meta = json.load(open(mpath))
    fit = [i for i, m in enumerate(meta) if m["split"] == "fit"]; te = [i for i, m in enumerate(meta) if m["split"] == a.split]
    y = np.array([m["top"] for m in meta]); hgt = np.array([(m["box"][1] + m["box"][3]) / 2 for m in meta])
    con = np.array([m["contact"] for m in meta])
    coords = np.array([[m["box"][0], m["box"][1], m["box"][2] - m["box"][0], m["box"][3] - m["box"][1]] for m in meta], float)
    res = dict(split=a.split, n_fit=len(fit), n_test=len(te), per={})
    sources = {"coords": coords}
    for e in a.encoders.split(","):
        X = np.load(os.path.join(CACHE, f"{e}.npy")).astype(np.float64)
        sources[e] = np.concatenate([centre_by_object(X, meta, fit)[fit], centre_by_object(X, meta, te)[te]])
    for name, X in sources.items():
        Xf, Xt = (X[fit], X[te]) if name == "coords" else (X[: len(fit)], X[len(fit):])
        sc, (cv, C) = probe_scores(Xf, y[fit], Xt)
        from sklearn.metrics import roc_auc_score
        r = dict(cv_fit=float(cv), C=C, auroc_raw=float(roc_auc_score(y[te], sc)))
        r["auroc_binned"], r["n_binned"] = binned_auroc(sc, y[te], hgt[te])
        for c, lab in ((0, "gap"), (1, "contact")):
            s = con[te] == c
            r[f"auroc_binned_{lab}"], _ = binned_auroc(sc[s], y[te][s], hgt[te][s], nb=6)
        res["per"][name] = r
        log(f"[roles] {a.split} {name:9s} raw {r['auroc_raw']:.3f}  height-binned {r['auroc_binned']:.3f} "
            f"(gap {r['auroc_binned_gap']:.3f}, contact {r['auroc_binned_contact']:.3f})  cv {cv:.3f} C {C}")
    dump(res, os.path.join(RUN, f"score_{a.split}.json"))


if __name__ == "__main__":
    main()
