"""Phase 2, G1: do vision encoders that never saw text organise object classes like language models do?
Exploratory on the 'explore' classes (lab/data/vision.py; 60 of 100), held-out 'test' classes reserved.

Images: CIFAR-100 test split, the first 50 images of every class (prototype halves: images 0-24 / 25-49).
Vision models (separately): dinov2s (self-supervised, no text), vit-sup (ImageNet-supervised, no text),
clip-vis (CLIP ViT-B/32 vision tower: trained against text), vit-rand (random init, floor).
Embedding per image: CLS token of the last layer (pooler for CLIP), and mean patch token.
Language models: class word in the bank carrier "Here is a word: {}", last token of the word, all layers.
RDM: 1 - cosine of mean-centred class prototypes. RSA: Spearman over the upper triangle.
Reported per (vision, LM): RSA at LM depth 0.5 (primary) and max over LM layers >= 1 (secondary, with a
permutation null that also takes the max over layers); image split-half ceiling RSA(half A, half B);
partial_mid = RSA at depth 0.5 controlling (Spearman partial) for the random-init ViT's RDM (low-level image
statistics; added after the explore run showed vit-rand RSA 0.18-0.23).

    python3 -m experiments.p2_vision extract      # caches (vision: cache/vision_v1, words: cache/vision_words_v1)
    python3 -m experiments.p2_vision analyse --split explore
"""
import argparse
import glob
import io
import json
import os

import numpy as np
import torch
from scipy.stats import spearmanr

from lab.data.vision import ARTIFACT, COARSE, FINE, split, word
from lab.extract import extract, load_cache
from lab.runs import Logger, dump

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VCACHE = os.path.join(ROOT, "cache", "vision_v1")
WCACHE = os.path.join(ROOT, "cache", "vision_words_v1")
VISION = {"dinov2s": "facebook/dinov2-small", "vit-sup": "google/vit-base-patch16-224",
          "clip-vis": "openai/clip-vit-base-patch32", "vit-rand": "google/vit-base-patch16-224"}
LMS = ["qwen0.5b", "qwen1.5b", "qwen3b", "smollm1.7b", "olmo1b", "rand:qwen1.5b"]
N_IMG = 50


def images():
    import pandas as pd
    from PIL import Image
    p = glob.glob(os.path.join(ROOT, "data", "external", "cifar100", "**", "test-*.parquet"), recursive=True)
    if not p:
        from huggingface_hub import hf_hub_download
        p = [hf_hub_download("uoft-cs/cifar100", "cifar100/test-00000-of-00001.parquet", repo_type="dataset",
                             local_dir=os.path.join(ROOT, "data", "external", "cifar100"))]
    d = pd.read_parquet(p[0])
    sel = []
    for c in range(100):
        sel += list(d.index[d.fine_label == c][:N_IMG])
    d = d.loc[sel]
    imgs = [Image.open(io.BytesIO(x["bytes"])).convert("RGB") for x in d.img]
    f2c = dict(zip(d.fine_label.astype(int), d.coarse_label.astype(int)))
    return imgs, d.fine_label.values.astype(int), f2c


@torch.no_grad()
def extract_vision(name, imgs, log, bs=64):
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
        o = model(pixel_values=x["pixel_values"])
        h = o.last_hidden_state
        cls.append((o.pooler_output if name == "clip-vis" else h[:, 0]).float().numpy())
        mean.append(h[:, 1:].mean(1).float().numpy())
    os.makedirs(VCACHE, exist_ok=True)
    np.savez(out, cls=np.concatenate(cls), mean=np.concatenate(mean))
    log(f"[vision] {name}: {len(imgs)} images, d={cls[0].shape[1]}")


def word_facts():
    facts = []
    for k, f in enumerate(FINE):
        w = word(f); t = f"Here is a word: {w}"
        facts.append(dict(id=k, row_id=f, prompt=t, subj_start=t.rindex(w), subj_end=len(t), answer="."))
    return facts


def rdm(P):
    P = P - P.mean(0)
    P = P / np.linalg.norm(P, axis=1, keepdims=True)
    return 1 - P @ P.T


def tri(D):
    return D[np.triu_indices(len(D), 1)]


def protos(E, labels, cls_idx, half=None):
    out = []
    for c in cls_idx:
        idx = np.where(labels == c)[0]
        if half == 0:
            idx = idx[: len(idx) // 2]
        elif half == 1:
            idx = idx[len(idx) // 2:]
        out.append(E[idx].mean(0))
    return np.array(out, np.float64)


def analyse(sp, log, n_perm=1000, seed=0):
    _, labels, f2c = images_meta()
    assign = split(f2c, seed=0)
    cls_idx = [c for c in range(100) if assign[c] == sp]
    nat = [k for k, c in enumerate(cls_idx) if COARSE[f2c[c]] not in ARTIFACT]
    art = [k for k, c in enumerate(cls_idx) if COARSE[f2c[c]] in ARTIFACT]
    log(f"[vision] split {sp}: {len(cls_idx)} classes ({len(nat)} natural, {len(art)} artifact)")
    W = {}
    for m in LMS:
        X, _ = load_cache(os.path.join(WCACHE, m.replace(":", "_")), "subj")
        W[m] = X[:, cls_idx].astype(np.float64)
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(len(cls_idx)) for _ in range(n_perm)]
    res = dict(split=sp, classes=[FINE[c] for c in cls_idx], n_natural=len(nat), n_artifact=len(art), per={})
    zr = np.load(os.path.join(VCACHE, "vit-rand.npz"))
    Drand = {tok: rdm(protos(zr[tok].astype(np.float64), labels, cls_idx)) for tok in ("cls", "mean")}
    for v in VISION:
        z = np.load(os.path.join(VCACHE, f"{v}.npz"))
        for tok in ("cls", "mean"):
            E = z[tok].astype(np.float64)
            Dv = rdm(protos(E, labels, cls_idx))
            ceil = spearmanr(tri(rdm(protos(E, labels, cls_idx, 0))), tri(rdm(protos(E, labels, cls_idx, 1)))).correlation
            for m in LMS:
                L = W[m].shape[0] - 1
                Dl = [rdm(W[m][l]) for l in range(L + 1)]
                per_layer = [spearmanr(tri(Dv), tri(Dl[l])).correlation for l in range(L + 1)]
                mid = int(round(0.5 * L))
                best = int(np.argmax(per_layer[1:]) + 1)
                tv = tri(Dv)
                null_max = []
                for p in perms[:200]:  # max-over-layers null (permute class labels of the vision RDM)
                    tp = tri(Dv[np.ix_(p, p)])
                    null_max.append(max(spearmanr(tp, tri(Dl[l])).correlation for l in range(1, L + 1, 2)))
                null_mid = [spearmanr(tri(Dv[np.ix_(p, p)]), tri(Dl[mid])).correlation for p in perms]
                sub = {}
                for name, ks in (("natural", nat), ("artifact", art)):
                    if len(ks) >= 6:
                        sub[name] = float(spearmanr(tri(Dv[np.ix_(ks, ks)]), tri(Dl[mid][np.ix_(ks, ks)])).correlation)
                pr = partial_spearman(tri(Dv), tri(Dl[mid]), tri(Drand[tok])) if v != "vit-rand" else None
                res["per"][f"{v}|{tok}|{m}"] = dict(mid=float(per_layer[mid]), partial_mid=pr, best=float(per_layer[best]), best_layer=best,
                                                   L=L, ceiling=float(ceil),
                                                   p_mid=float((np.sum(np.array(null_mid) >= per_layer[mid]) + 1) / (len(null_mid) + 1)),
                                                   null_max95=float(np.percentile(null_max, 95)), sub=sub,
                                                   per_layer=[float(x) for x in per_layer])
                log(f"[vision] {v}/{tok} vs {m}: mid {per_layer[mid]:+.3f} (p {res['per'][f'{v}|{tok}|{m}']['p_mid']:.3f}) "
                    f"best {per_layer[best]:+.3f}@{best}/{L} null95max {np.percentile(null_max, 95):+.3f} ceil {ceil:.2f} sub {sub}")
    return res


def partial_spearman(x, y, z):
    """Spearman partial correlation of x and y controlling for z (Pearson on ranks, residualised on rank(z))."""
    from scipy.stats import rankdata
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    A = np.c_[np.ones_like(rz), rz]
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def images_meta():
    path = os.path.join(VCACHE, "labels.json")
    if os.path.exists(path):
        j = json.load(open(path)); return None, np.array(j["labels"]), {int(k): v for k, v in j["f2c"].items()}
    imgs, labels, f2c = images()
    os.makedirs(VCACHE, exist_ok=True)
    json.dump(dict(labels=labels.tolist(), f2c={int(k): int(v) for k, v in f2c.items()}), open(path, "w"))
    return imgs, labels, f2c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["extract", "analyse"])
    ap.add_argument("--split", default="explore")
    a = ap.parse_args()
    run = os.path.join(ROOT, "runs", "p2-vision"); os.makedirs(run, exist_ok=True)
    log = Logger(os.path.join(run, "log.txt"))
    if a.what == "extract":
        imgs, labels, f2c = images()
        images_meta()
        for v in VISION:
            extract_vision(v, imgs, log)
        for m in LMS:
            extract(m, word_facts(), os.path.join(WCACHE, m.replace(":", "_")), batch_size=64, log=log)
        log("[vision] extract done")
    else:
        res = analyse(a.split, log)
        dump(res, os.path.join(run, f"results_{a.split}.json"))


if __name__ == "__main__":
    main()
