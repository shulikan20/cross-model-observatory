"""E2b (FINDINGS 2026-12-17 pre-registration): vision-LM class structure on Tiny-ImageNet against a PPMI baseline.
    python3 experiments/p2_e2b_vision_ppmi.py
"""
import json, os, sys
import numpy as np
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.p2_e2_conv_ppmi import BASE, WORD, glove_words, ppmi_words
from experiments.p2_geo_calib import load_lm
from experiments.p2_tin_convention import CLASSES, VC, WC
from experiments.p2_vision import protos

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "p2-e2b-vision-ppmi" + ("-glove" if BASE == "glove" else ""))
TRAINED = ["qwen0.5b", "qwen1.5b", "qwen3b", "smollm1.7b", "olmo1b"]


def rdm(X):
    Xc = X - X.mean(0); U = Xc / np.linalg.norm(Xc, axis=1, keepdims=True)
    return (1 - U @ U.T)[np.triu_indices(len(X), 1)]


def pcorr(a, b, ctrls):
    """Spearman partial correlation of a and b controlling every vector in ctrls (ranks, linear residuals)."""
    ra, rb = rankdata(a), rankdata(b)
    C = np.c_[np.ones_like(ra)] if not ctrls else np.c_[np.ones_like(ra), np.stack([rankdata(c) for c in ctrls], 1)]
    res = lambda y: y - C @ np.linalg.lstsq(C, y, rcond=None)[0]  # noqa: E731
    return float(np.corrcoef(res(ra), res(rb))[0, 1])


def main():
    os.makedirs(OUT, exist_ok=True)
    labels = np.array(json.load(open(os.path.join(VC, "labels.json"))))
    idx = list(range(len(CLASSES)))
    V = {v: protos(np.load(os.path.join(VC, f"{v}.npz"))["cls"].astype(np.float64), labels, idx)
         for v in ("dinov2s", "vit-sup", "vit-rand")}
    W = {}
    for m in TRAINED + ["rand:qwen1.5b"]:
        X = load_lm(WC, m, idx); W[m] = X[int(round(0.5 * (X.shape[0] - 1)))]
    toks = {c: WORD.findall(c.lower()) for c in CLASSES}
    words = sorted({w for t in toks.values() for w in t})
    Ew, info = ppmi_words(words, 5, n_docs=40000) if BASE == "ppmi" else glove_words(words)
    res = dict(n_classes=len(CLASSES), missing_words=[w for w in words if w not in Ew],
               low_count=sorted(w for w, n in info["target_counts"].items() if n < 20), subsets={})
    for sub in ("all", "single_word"):
        use = [i for i, c in enumerate(CLASSES) if toks[c] and all(w in Ew for w in toks[c]) and (sub == "all" or len(toks[c]) == 1)]
        P = np.array([np.mean([Ew[w] for w in toks[CLASSES[i]]], 0) for i in use])
        d = {k: rdm(x[use]) for k, x in {**V, **W}.items()}; dP = rdm(P)
        cells = {}
        for v in ("dinov2s", "vit-sup"):
            sub_ppmi = pcorr(d[v], dP, [d["vit-rand"]])
            for m in TRAINED + ["rand:qwen1.5b"]:
                r = dict(rsa=float(spearmanr(d[v], d[m])[0]), p_vr=pcorr(d[v], d[m], [d["vit-rand"]]),
                         p_vr_ppmi=pcorr(d[v], d[m], [d["vit-rand"], dP]), ppmi_vr=sub_ppmi,
                         lm_ppmi=float(spearmanr(d[m], dP)[0]))
                r["ratio"] = r["p_vr_ppmi"] / r["p_vr"] if r["p_vr"] else None
                r["subst"] = sub_ppmi / r["p_vr"] if r["p_vr"] else None
                cells[f"{v}|{m}"] = r
        tc = [cells[f"{v}|{m}"] for v in ("dinov2s", "vit-sup") for m in TRAINED]
        summ = dict(n=len(use), mean_p_vr=float(np.mean([c["p_vr"] for c in tc])),
                    mean_p_vr_ppmi=float(np.mean([c["p_vr_ppmi"] for c in tc])),
                    mean_ratio=float(np.mean([c["ratio"] for c in tc])), mean_subst=float(np.mean([c["subst"] for c in tc])))
        summ.update(P1=bool(summ["mean_ratio"] >= 0.5), P2=bool(summ["mean_subst"] < 0.8), kill=bool(summ["mean_ratio"] < 0.3))
        res["subsets"][sub] = dict(summary=summ, cells=cells)
        print(sub, json.dumps(summ))
        for k, c in cells.items():
            print(f"  {k:22s} rsa {c['rsa']:+.3f} p|vr {c['p_vr']:+.3f} p|vr,ppmi {c['p_vr_ppmi']:+.3f} ppmi|vr {c['ppmi_vr']:+.3f} lm~ppmi {c['lm_ppmi']:+.3f}")
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
