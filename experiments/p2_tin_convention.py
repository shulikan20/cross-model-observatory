"""G5: nature vs convention inside ONE photo domain (Tiny-ImageNet). FINDINGS 2026-12-14 G5 expectations.

H-028 compared photos of objects (CIFAR) with rendered flags, a domain confound. Here all classes are photos from the same
set; groups (lab/data/tinyimagenet.py, fixed from names): convention (16), natural (47), functional (38).
Per group: class prototypes (mean over 50 images), vision RDM (CLS; CLIP pooler) vs LM word RDM at depth 0.5
("Here is a word: {w}", last token of the word). Sub-RSA = Spearman over the group's pairs; partial = controlling for
the random ViT's RDM. Size-matched: natural and functional are subsampled to 16 classes, 20 seeded draws.

    python3 -m experiments.p2_tin_convention extract
    python3 -m experiments.p2_tin_convention analyse
"""
import argparse
import io
import json
import os

import numpy as np
import torch
from scipy.stats import spearmanr

from experiments.p2_vision import VISION, partial_spearman, protos, rdm, tri
from lab.data.tinyimagenet import GROUPS
from lab.extract import extract, load_cache
from lab.runs import Logger, dump

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VC = os.path.join(ROOT, "cache", "vision_tin_v1")
WC = os.path.join(ROOT, "cache", "vision_tin_words_v1")
DATA = os.path.join(ROOT, "data", "external", "tinyimagenet")
LMS = ["qwen0.5b", "qwen1.5b", "qwen3b", "smollm1.7b", "olmo1b", "rand:qwen1.5b"]
CLASSES = [c for g in GROUPS.values() for c in g]


def class_names():
    info = json.load(open(os.path.join(DATA, "dataset_infos.json")))
    wnids = info[list(info)[0]]["features"]["label"]["names"]
    import re
    i2d = dict(re.findall(r'"(n\d{8})": "([^"]*)"', open(os.path.join(DATA, "classes.py")).read()))  # parsed as text
    return [i2d[n].split(",")[0] for n in wnids]


def images():
    import glob

    import pandas as pd
    from PIL import Image
    d = pd.read_parquet(glob.glob(os.path.join(DATA, "data", "valid-*.parquet"))[0])
    names = class_names()
    imgs, labels = [], []
    for k, c in enumerate(CLASSES):
        lab = names.index(c)
        for x in d.image[d.label == lab][:50]:
            imgs.append(Image.open(io.BytesIO(x["bytes"])).convert("RGB")); labels.append(k)
    return imgs, np.array(labels)


@torch.no_grad()
def extract_vision(name, imgs, log, bs=64):
    from transformers import AutoImageProcessor, AutoModel, CLIPVisionModel, ViTConfig, ViTModel
    out = os.path.join(VC, f"{name}.npz")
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
    cls = []
    for i in range(0, len(imgs), bs):
        o = model(pixel_values=proc(images=imgs[i:i + bs], return_tensors="pt")["pixel_values"])
        cls.append((o.pooler_output if name == "clip-vis" else o.last_hidden_state[:, 0]).float().numpy())
    os.makedirs(VC, exist_ok=True)
    np.savez(out, cls=np.concatenate(cls))
    log(f"[g5] {name}: {len(imgs)} images")


def word_facts():
    facts = []
    for k, c in enumerate(CLASSES):
        t = f"Here is a word: {c}"
        facts.append(dict(id=k, row_id=c, prompt=t, subj_start=t.rindex(c), subj_end=len(t), answer="."))
    return facts


def analyse(log, n_draw=20, n_perm=1000, seed=0):
    labels = np.array(json.load(open(os.path.join(VC, "labels.json"))))
    allidx = list(range(len(CLASSES)))
    P = {v: protos(np.load(os.path.join(VC, f"{v}.npz"))["cls"].astype(np.float64), labels, allidx) for v in VISION}
    W = {}
    for m in LMS:
        X, _ = load_cache(os.path.join(WC, m.replace(":", "_")), "subj")
        L = X.shape[0] - 1; W[m] = X[int(round(0.5 * L))].astype(np.float64)
    rng = np.random.default_rng(seed)
    base = {g: [CLASSES.index(c) for c in cs] for g, cs in GROUPS.items()}
    draws = {"convention": [base["convention"]]}
    for g in ("natural", "functional"):
        draws[g] = [sorted(rng.choice(base[g], 16, replace=False).tolist()) for _ in range(n_draw)]
    res = {}
    for g, D in draws.items():
        for v in VISION:
            for m in LMS:
                rs, ps = [], []
                for ks in D:
                    Dv, Dl, Dr = rdm(P[v][ks]), rdm(W[m][ks]), rdm(P["vit-rand"][ks])
                    rs.append(spearmanr(tri(Dv), tri(Dl)).correlation)
                    ps.append(partial_spearman(tri(Dv), tri(Dl), tri(Dr)) if v != "vit-rand" else np.nan)
                cell = dict(rsa=float(np.mean(rs)), rsa_sd=float(np.std(rs)), partial=float(np.nanmean(ps)) if v != "vit-rand" else None)
                if g == "convention":
                    ks = D[0]; Dv, Dl = rdm(P[v][ks]), rdm(W[m][ks])
                    null = [spearmanr(tri(Dv[np.ix_(p, p)]), tri(Dl)).correlation for p in (rng.permutation(16) for _ in range(n_perm))]
                    cell["p"] = float((np.sum(np.array(null) >= rs[0]) + 1) / (n_perm + 1))
                res[f"{g}|{v}|{m}"] = cell
        log(f"[g5] analysed {g}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["extract", "analyse"])
    a = ap.parse_args()
    run = os.path.join(ROOT, "runs", "p2-tin-convention"); os.makedirs(run, exist_ok=True)
    log = Logger(os.path.join(run, "log.txt"))
    if a.what == "extract":
        imgs, labels = images()
        os.makedirs(VC, exist_ok=True)
        json.dump(labels.tolist(), open(os.path.join(VC, "labels.json"), "w"))
        for v in VISION:
            extract_vision(v, imgs, log)
        for m in LMS:
            extract(m, word_facts(), os.path.join(WC, m.replace(":", "_")), batch_size=64, log=log)
        log("[g5] extract done")
    else:
        dump(analyse(log), os.path.join(run, "results.json"))


if __name__ == "__main__":
    main()
