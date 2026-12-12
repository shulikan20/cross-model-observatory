"""Backlog 5: portable early-exit draft heads.

Draft head of model X at layer l: ridge map h_X^l -> h_X^final (post-norm), then X's own LM head.
Draft acceptance (greedy speculative decoding) = P(draft argmax == X's full-model argmax next token).

Portability: a head trained on A is used by B. B's layer-lB state is mapped into A's layer-lA space
(Procrustes fit on token-aligned positions of a training corpus; requires a shared tokenizer, so the
primary test is the Qwen2.5-1.5B <-> Qwen2.5-3B family pair), then A's head predicts B's next token.

Conditions (target = recipient B's own greedy next token, held-out articles):
  own_head          B's head at lB (trained on B) - upper reference
  portable_procr    A's head after Procrustes B->A
  portable_ridge    A's head after ridge B->A (stronger linear map, same data)
  ctrl_random_rot   A's head after a random rotation (same centring/scale)
  draft_model_A     A's full-model next token (classical small/large draft model)
  unigram           most frequent target token in train
Layers: same fraction of depth for A and B, fractions in config.

    python -m experiments.b5_draft_heads --config configs/b5.yaml
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import yaml
from huggingface_hub import hf_hub_download

from lab import align, models
from lab.metrics import bootstrap_mean_ci
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def corpus(cfg):
    p = hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/validation-00000-of-00001.parquet",
                        repo_type="dataset", revision=cfg["wikitext_revision"])
    lines = [t for t in pq.read_table(p).column("text").to_pylist()]
    arts, cur = [], []
    for t in lines:  # articles start with " = Title = "
        if t.startswith(" = ") and not t.startswith(" = = ") and cur:
            arts.append("".join(cur))
            cur = []
        cur.append(t)
    arts.append("".join(cur))
    return arts


@torch.no_grad()
def run_model(name, chunks, layers_frac, out_dir, log, bs=16):
    path = os.path.join(out_dir, f"{name}.npz")
    if os.path.exists(path):
        return
    model, tok = models.load(name)
    L = models.n_layers(model)
    ls = sorted({max(1, int(round(f * L))) for f in layers_frac})
    H = {l: [] for l in ls}
    fin, tgt = [], []
    t0 = time.time()
    for i in range(0, len(chunks), bs):
        ids = torch.tensor(chunks[i:i + bs])
        out = model(input_ids=ids, output_hidden_states=True)
        for l in ls:
            H[l].append(out.hidden_states[l][:, 1:].reshape(-1, out.hidden_states[l].shape[-1]).float().numpy().astype(np.float16))
        fin.append(out.hidden_states[L][:, 1:].reshape(-1, out.hidden_states[L].shape[-1]).float().numpy().astype(np.float16))
        tgt.append(out.logits[:, 1:].argmax(-1).reshape(-1).numpy())
        if (i // bs) % 20 == 0:
            log(f"[b5] {name} {i + len(ids)}/{len(chunks)} chunks {time.time() - t0:.0f}s")
    np.savez(path, layers=np.array(ls), target=np.concatenate(tgt), final=np.concatenate(fin),
             **{f"h{l}": np.concatenate(H[l]) for l in ls})
    W = model.lm_head.weight.detach().float().numpy().astype(np.float16)
    np.save(os.path.join(out_dir, f"{name}_lmhead.npy"), W)
    del model


def ridge(X, Y, alpha):
    """alpha is relative to the mean eigenvalue of the centred Gram matrix."""
    mx, my = X.mean(0), Y.mean(0)
    A = X - mx
    G = A.T @ A
    W = np.linalg.solve(G + alpha * np.trace(G) / len(G) * np.eye(len(G)), A.T @ (Y - my))
    return lambda Z: (Z - mx) @ W + my


def ridge_cv(X, Y, Xv, tv, lm, alphas):
    """Pick alpha by next-token agreement on a validation slice of the train chunks."""
    best = None
    for a in alphas:
        f = ridge(X, Y, a)
        acc = float(np.mean(argmax_logits(f(Xv), lm) == tv))
        if best is None or acc > best[0]:
            best = (acc, a, f)
    return best[2], best[1], best[0]


def argmax_logits(H, W, chunk=2048):
    out = []
    Wt = torch.tensor(W, dtype=torch.float32).T
    for i in range(0, len(H), chunk):
        out.append((torch.tensor(H[i:i + chunk], dtype=torch.float32) @ Wt).argmax(-1).numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/b5.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    run_dir = make_run_dir(cfg, os.path.join(ROOT, "runs", f"{cfg['date']}_{cfg['name']}"))
    log = Logger(os.path.join(run_dir, "log.txt"))
    cache = os.path.join(ROOT, "cache", "b5", f"T{cfg['chunk_len']}_tr{cfg['n_train_chunks']}_te{cfg['n_test_chunks']}_"
                         + "_".join(str(f) for f in cfg["layer_fracs"]))
    os.makedirs(cache, exist_ok=True)
    arts = corpus(cfg)
    rng = np.random.default_rng(cfg["seed"])
    order = rng.permutation(len(arts))
    n_test_art = int(len(arts) * cfg["test_frac"])
    split_of = {int(a): ("test" if k < n_test_art else "train") for k, a in enumerate(order)}
    # shared tokenizer for the family pair -> identical chunks for both models
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(models.MODELS[cfg["pair"][0]][0], revision=models.MODELS[cfg["pair"][0]][1])
    tok2 = AutoTokenizer.from_pretrained(models.MODELS[cfg["pair"][1]][0], revision=models.MODELS[cfg["pair"][1]][1])
    assert tok.get_vocab() == tok2.get_vocab(), "pair must share a tokenizer"
    T = cfg["chunk_len"]
    chunks, csplit = [], []
    for a in range(len(arts)):
        ids = tok(arts[a], add_special_tokens=False)["input_ids"]
        for s in range(0, len(ids) - T, T):
            chunks.append(ids[s:s + T + 1])  # native format; position 0 (sink) is dropped from all analyses
            csplit.append(split_of[a])
    csplit = np.array(csplit)
    keep_tr = np.where(csplit == "train")[0][: cfg["n_train_chunks"]]
    keep_te = np.where(csplit == "test")[0][: cfg["n_test_chunks"]]
    sel = np.r_[keep_tr, keep_te]
    chunks = [chunks[i] for i in sel]
    is_test = np.r_[np.zeros(len(keep_tr), bool), np.ones(len(keep_te), bool)]
    pos_test = np.repeat(is_test, T)
    n_val_chunks = max(1, len(keep_tr) // 5)  # last 20% of train chunks: validation for ridge alpha
    pos_val = np.repeat(np.r_[np.zeros(len(keep_tr) - n_val_chunks, bool), np.ones(n_val_chunks, bool),
                              np.zeros(len(keep_te), bool)], T)
    log(f"[b5] {len(keep_tr)} train / {len(keep_te)} test chunks of {T} tokens")
    for m in cfg["pair"]:
        run_model(m, chunks, cfg["layer_fracs"], cache, log)
    D = {m: np.load(os.path.join(cache, f"{m}.npz")) for m in cfg["pair"]}
    LM = {m: np.load(os.path.join(cache, f"{m}_lmhead.npy")) for m in cfg["pair"]}
    for m in cfg["pair"]:  # sanity: cached final states + LM head reproduce the model's own argmax
        agree = float(np.mean(argmax_logits(D[m]["final"][:4096], LM[m]) == D[m]["target"][:4096]))
        log(f"[b5] sanity {m}: final-state argmax agreement {agree:.4f}")
        assert agree > 0.97, f"final-state/LM-head misalignment for {m}"
    # attention-sink tokens (norm > ratio x median at any analysed layer, either model) are dropped from
    # fitting and scoring, as in M1 (D-012b); they otherwise dominate the Procrustes fit and scale
    ok = np.ones(len(pos_test), bool)
    for m in cfg["pair"]:
        for l in D[m]["layers"]:
            nrm = np.linalg.norm(D[m][f"h{l}"].astype(np.float32), axis=1)
            ok &= nrm < cfg["outlier_norm_ratio"] * np.median(nrm)
    log(f"[b5] dropped {int((~ok).sum())} sink tokens of {len(ok)} ({(~ok).mean():.4f})")
    results = {"n_dropped_sink_tokens": int((~ok).sum()), "n_tokens": int(len(ok))}
    for A, B in [cfg["pair"], cfg["pair"][::-1]]:
        tgtB = D[B]["target"]
        tgtA = D[A]["target"]
        te, tr, va = pos_test & ok, ~pos_test & ~pos_val & ok, pos_val & ok
        res = {"draft_model_A": bootstrap_mean_ci((tgtA[te] == tgtB[te]).astype(float), n_boot=cfg["n_boot"])}
        uni = np.bincount(tgtB[tr]).argmax()
        res["unigram"] = bootstrap_mean_ci((tgtB[te] == uni).astype(float), n_boot=cfg["n_boot"])
        for lA, lB in zip(D[A]["layers"], D[B]["layers"]):
            hA, hB = D[A][f"h{lA}"].astype(np.float64), D[B][f"h{lB}"].astype(np.float64)
            sub = rng.choice(np.where(tr)[0], size=min(cfg["n_fit"], tr.sum()), replace=False)
            headA, aA, vA = ridge_cv(hA[sub], D[A]["final"][sub].astype(np.float64), hA[va], tgtA[va], LM[A], cfg["ridge_alphas"])
            headB, aB, vB = ridge_cv(hB[sub], D[B]["final"][sub].astype(np.float64), hB[va], tgtB[va], LM[B], cfg["ridge_alphas"])
            mp = align.fit_procrustes(hB[sub], hA[sub])
            rr = align.fit_random_rotation(hB[sub], hA[sub], np.random.default_rng(cfg["seed"]))
            # B->A ridge map: alpha chosen on val by downstream agreement through A's head
            best = None
            for a in cfg["ridge_alphas"]:
                f = ridge(hB[sub], hA[sub], a)
                acc = float(np.mean(argmax_logits(headA(f(hB[va])), LM[A]) == tgtB[va]))
                if best is None or acc > best[0]:
                    best = (acc, a, f)
            rg, aM = best[2], best[1]
            log(f"[b5] alphas: headA {aA} (val {vA:.3f}) headB {aB} (val {vB:.3f}) map {aM} (val {best[0]:.3f})")
            r = {}
            for name, feat, head, lm in [("own_head", hB[te], headB, LM[B]), ("portable_procr", mp(hB[te]), headA, LM[A]),
                                         ("portable_ridge", rg(hB[te]), headA, LM[A]), ("ctrl_random_rot", rr(hB[te]), headA, LM[A]),
                                         ("A_own_head_on_A", hA[te], headA, LM[A])]:
                pred = argmax_logits(head(feat), lm)
                ref = tgtA[te] if name == "A_own_head_on_A" else tgtB[te]
                r[name] = bootstrap_mean_ci((pred == ref).astype(float), n_boot=cfg["n_boot"])
            r["alphas"] = dict(headA=aA, headB=aB, map=aM)
            res[f"layers_A{lA}_B{lB}"] = r
            log(f"[b5] {A} head -> {B} (L{lA}/L{lB}): " + " ".join(f"{k}={v['mean']:.3f}" for k, v in r.items() if k != "alphas"))
        results[f"{A}__{B}"] = res
        log(f"[b5] {A}->{B} draft_model_A={res['draft_model_A']['mean']:.3f} unigram={res['unigram']['mean']:.3f}")
    dump(results, os.path.join(run_dir, "results.json"))


if __name__ == "__main__":
    main()
