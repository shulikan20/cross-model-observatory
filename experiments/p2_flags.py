"""Phase 2, G2: institutional symbols. Do vision models organise country FLAGS like language models organise the
country NAMES? Exploratory on 'explore' countries (lab/data/flags.py), 'test' held out.

Flags: SVG rendered to 224x168 PNG (cairosvg), white-padded to 224x224. One image per flag (no split-half ceiling).
Vision models and embeddings as in p2_vision (CLS; mean-patch also stored). LMs: country name in the bank carrier,
last token of the name, all layers. RDMs: 1 - cosine of centred vectors; RSA: Spearman over the upper triangle.
External reference structure (task description, not model state): continent RDM (0 same continent, 1 different).
Reported per (vision, LM): RSA at LM depth 0.5 + permutation p; partial vs vit-rand; partial vs continent;
and RSA of each model's RDM with the continent RDM.

    python3 -m experiments.p2_flags extract
    python3 -m experiments.p2_flags analyse --split explore
"""
import argparse
import io
import os

import numpy as np
import torch
from scipy.stats import spearmanr

from experiments.p2_vision import LMS, VISION, partial_spearman, rdm, tri
from lab.data.flags import countries
from lab.extract import extract, load_cache
from lab.runs import Logger, dump

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VCACHE = os.path.join(ROOT, "cache", "flags_v1")
WCACHE = os.path.join(ROOT, "cache", "flags_words_v1")


def render(svg):
    import cairosvg
    from PIL import Image
    png = cairosvg.svg2png(url=svg, output_width=224, output_height=168)
    im = Image.open(io.BytesIO(png)).convert("RGBA")
    bg = Image.new("RGBA", (224, 224), (255, 255, 255, 255)); bg.paste(im, (0, 28), im)
    return bg.convert("RGB")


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
    log(f"[flags] {name}: {len(imgs)} flags")


def facts(C):
    out = []
    for k, x in enumerate(C):
        t = f"Here is a word: {x['name']}"
        out.append(dict(id=k, row_id=x["code"], prompt=t, subj_start=t.rindex(x["name"]), subj_end=len(t), answer="."))
    return out


def analyse(sp, log, n_perm=1000, seed=0):
    C = countries()
    idx = [i for i, x in enumerate(C) if x["split"] == sp]
    cont = np.array([C[i]["continent"] for i in idx])
    Dc = (cont[:, None] != cont[None, :]).astype(float)
    W = {}
    for m in LMS:
        X, _ = load_cache(os.path.join(WCACHE, m.replace(":", "_")), "subj")
        W[m] = X[:, idx].astype(np.float64)
    rng = np.random.default_rng(seed); perms = [rng.permutation(len(idx)) for _ in range(n_perm)]
    res = dict(split=sp, n=len(idx), per={}, continent={})
    zr = np.load(os.path.join(VCACHE, "vit-rand.npz"))
    Drand = {tok: rdm(zr[tok][idx].astype(np.float64)) for tok in ("cls", "mean")}
    for m in LMS:
        L = W[m].shape[0] - 1
        res["continent"][m] = float(spearmanr(tri(rdm(W[m][int(round(0.5 * L))])), tri(Dc)).correlation)
    for v in VISION:
        z = np.load(os.path.join(VCACHE, f"{v}.npz"))
        for tok in ("cls", "mean"):
            Dv = rdm(z[tok][idx].astype(np.float64))
            res["continent"][f"{v}|{tok}"] = float(spearmanr(tri(Dv), tri(Dc)).correlation)
            for m in LMS:
                L = W[m].shape[0] - 1; mid = int(round(0.5 * L)); Dl = rdm(W[m][mid])
                r = spearmanr(tri(Dv), tri(Dl)).correlation
                null = [spearmanr(tri(Dv[np.ix_(p, p)]), tri(Dl)).correlation for p in perms]
                res["per"][f"{v}|{tok}|{m}"] = dict(
                    mid=float(r), p_mid=float((np.sum(np.array(null) >= r) + 1) / (n_perm + 1)),
                    partial_rand=partial_spearman(tri(Dv), tri(Dl), tri(Drand[tok])) if v != "vit-rand" else None,
                    partial_cont=partial_spearman(tri(Dv), tri(Dl), tri(Dc)))
                x = res["per"][f"{v}|{tok}|{m}"]
                log(f"[flags] {sp} {v}/{tok} vs {m}: {r:+.3f} (p {x['p_mid']:.3f}) partial_rand {x['partial_rand']} partial_cont {x['partial_cont']:+.3f}")
    log(f"[flags] continent RSA: {res['continent']}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["extract", "analyse"])
    ap.add_argument("--split", default="explore")
    a = ap.parse_args()
    run = os.path.join(ROOT, "runs", "p2-flags"); os.makedirs(run, exist_ok=True)
    log = Logger(os.path.join(run, "log.txt"))
    C = countries()
    if a.what == "extract":
        imgs = [render(x["svg"]) for x in C]
        log(f"[flags] rendered {len(imgs)} flags")
        for v in VISION:
            extract_vision(v, imgs, log)
        for m in LMS:
            extract(m, facts(C), os.path.join(WCACHE, m.replace(":", "_")), batch_size=64, log=log)
        log("[flags] extract done")
    else:
        dump(analyse(a.split, log), os.path.join(run, f"results_{a.split}.json"))


if __name__ == "__main__":
    main()
