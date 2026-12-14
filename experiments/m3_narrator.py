"""M3 (Block M, H-043): is a narrator with access to the doer's internal state grounded, and does it add anything
beyond the doer's own confidence?

Doer: answers two-digit multiplications greedily ("Q: What is a times b?\nA:"), correctness checked.
Signals for predicting the doer's correctness BEFORE / AFTER it answers (5-fold CV logistic probes, PCA 64):
  self      doer's own confidence: mean log-prob of its greedy answer tokens (and first-token margin)
  narr_q    narrator model reading the question only (its last-position states)            -> question difficulty
  narr_qa   narrator reading the question + the doer's answer text                         -> text access
  doer_st   the doer's own pre-answer states (last prompt position) read by a probe         -> internal-state access
  st+qa     doer_st and narr_qa features concatenated
Use: selective accuracy when abstaining on the 20% / 40% least-confident items per signal.

    python3 -m experiments.m3_narrator --config configs/m3_narrator.yaml [--smoke]
"""
import argparse, os, re, time

import numpy as np
import torch
import yaml
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.m1_forms import free_cache
from experiments.p2_stitch import all_states, layer_for
from lab import models
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def problems(seed, n, lo_a=100, hi_a=1000):  # 2026-12-14: 3x2-digit (2x2 was 90% correct with 2 shots)
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    while len(out) < n:
        a, b = int(rng.integers(lo_a, hi_a)), int(rng.integers(11, 100))
        if (a, b) in seen:
            continue
        seen.add((a, b)); out.append((a, b))
    return out


SHOTS = "Q: What is 123 times 13?\nA: 1599\nQ: What is 407 times 21?\nA: 8547\n"  # 2026-12-14 fix: answer format (FINDINGS)


def q_text(a, b):
    return SHOTS + f"Q: What is {a} times {b}?\nA:"


@torch.no_grad()
def doer_pass(model, tok, probs, layers, max_new=8):
    dev = next(model.parameters()).device
    rows, feats = [], {l: [] for l in layers}
    for a, b in probs:
        ids = models.encode(tok, q_text(a, b))
        st = all_states(model, tok, [ids], layers)[0]
        for l in layers:
            feats[l].append(st[l][-1])
        x = torch.tensor([ids], device=dev)
        out = model.generate(x, max_new_tokens=max_new, do_sample=False, output_scores=True, return_dict_in_generate=True,
                             pad_token_id=tok.eos_token_id)
        gen = out.sequences[0, len(ids):].tolist()
        lps = [float(torch.log_softmax(s[0].float(), -1)[t]) for s, t in zip(out.scores, gen)]
        text = tok.decode(gen)
        m = re.match(r"\s*(-?[\d,]+)", text)
        ans = int(m.group(1).replace(",", "")) if m and m.group(1).replace(",", "").lstrip("-").isdigit() else None
        # confidence over the number's tokens only
        k = 0
        for i in range(len(gen)):
            if re.fullmatch(r"\s*[\d,]*", tok.decode(gen[: i + 1])):
                k = i + 1
            else:
                break
        k = max(k, 1)
        s0 = torch.log_softmax(out.scores[0][0].float(), -1)
        top2 = torch.topk(s0, 2).values
        rows.append(dict(a=a, b=b, text=text, ans=ans, correct=ans == a * b, conf_mean=float(np.mean(lps[:k])),
                         format_ok=bool(re.match(r"\s*\d+\s*(\n|$)", text)),
                         conf_first=float(top2[0] - top2[1])))
    return rows, {l: np.stack(v).astype(np.float64) for l, v in feats.items()}


def cv_auc(X, y, seed, scores_only=False):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        if scores_only:
            p[te] = X[te, 0]
            continue
        k = min(64, X.shape[1], len(tr) - 1)
        clf = make_pipeline(StandardScaler(), PCA(k, random_state=seed), LogisticRegression(C=0.1, max_iter=2000))
        clf.fit(X[tr], y[tr]); p[te] = clf.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, p)), p


def selective(p, y, keep):
    idx = np.argsort(-p)[: int(round(keep * len(y)))]
    return float(y[idx].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/m3_narrator.yaml")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    if a.smoke:
        cfg = dict(cfg, name=cfg["name"] + "-smoke", n_problems=40)
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    probs = problems(cfg["seed"], cfg["n_problems"])
    t0 = time.time()
    model, tok = models.load(cfg["doer"]); L = models.n_layers(model)
    dl = {f: layer_for(L, f) for f in cfg["fracs"]}
    rows, DF = doer_pass(model, tok, probs, sorted(set(dl.values())))
    del model; free_cache()
    y = np.array([r["correct"] for r in rows], dtype=int)
    log(f"[m3] doer {cfg['doer']} accuracy {y.mean():.3f} ({time.time() - t0:.0f}s)")
    model, tok = models.load(cfg["narrator"]); Ln = models.n_layers(model)
    nl = {f: layer_for(Ln, f) for f in cfg["fracs"]}
    lay = sorted(set(nl.values()))
    Sq = all_states(model, tok, [models.encode(tok, q_text(r["a"], r["b"])) for r in rows], lay)
    Sqa = all_states(model, tok, [models.encode(tok, q_text(r["a"], r["b"]) + r["text"].split("\n")[0]) for r in rows], lay)
    del model; free_cache()
    res = dict(doer=cfg["doer"], narrator=cfg["narrator"], n=len(y), accuracy=float(y.mean()), signals={})
    P = {}
    for nm, col in (("self_mean", "conf_mean"), ("self_first", "conf_first")):
        auc, p = cv_auc(np.array([[r[col]] for r in rows]), y, cfg["seed"], scores_only=True); res["signals"][nm] = dict(auc=auc); P[nm] = p
    for f in cfg["fracs"]:
        F = str(f)
        Xq = np.stack([s[nl[f]][-1] for s in Sq]).astype(np.float64)
        Xqa = np.stack([s[nl[f]][-1] for s in Sqa]).astype(np.float64)
        Xd = DF[dl[f]]
        for nm, X in ((f"narr_q|{F}", Xq), (f"narr_qa|{F}", Xqa), (f"doer_st|{F}", Xd), (f"st+qa|{F}", np.hstack([Xd, Xqa]))):
            auc, p = cv_auc(X, y, cfg["seed"]); res["signals"][nm] = dict(auc=auc); P[nm] = p
    for nm, p in P.items():
        res["signals"][nm]["sel80"] = selective(p, y, 0.8); res["signals"][nm]["sel60"] = selective(p, y, 0.6)
    # label-shuffle floor for the probe pipeline
    rng = np.random.default_rng(cfg["seed"])
    res["shuffle_auc"] = cv_auc(DF[dl[cfg["fracs"][-1]]], rng.permutation(y), cfg["seed"])[0]
    res["rows"] = rows
    if cfg.get("save_preds"):  # 2026-12-14, M3b: out-of-fold predictions for the difficulty-stratified analysis
        res["preds"] = {nm: [float(v) for v in p] for nm, p in P.items()}
    dump(res, os.path.join(run, "result.json"))
    for nm, v in res["signals"].items():
        log(f"[m3] {nm} auc {v['auc']:.3f} sel80 {v['sel80']:.3f}")
    log("[m3] done")


if __name__ == "__main__":
    main()
