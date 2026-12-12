"""Backlog 4: latent vs text messages at equal bit budgets.

Sender A knows a fact; receiver B does not (held-out facts, selected relations, A recalls, B misses).
Latent message: A's subject state at lA -> top-k PCs (fit on A's train states) -> uniform q-bit
quantisation per coefficient (range = train 0.5/99.5 percentiles) -> dequantise -> back to A space ->
M1 Procrustes map -> patched into B's subject position at lB.  Bits = k * q.
Text message: A's own greedy answer (first answer word, from the cached continuation) prepended as
"<answer>. " hint to B's prompt, and a 1-token truncation. Bits = n_tokens * log2(|V_B|) (upper bound,
uncompressed). Also a 'wrong-hint' control (a random other answer of the relation) for the text channel,
and the full-precision latent for reference.
Score: B outputs the correct answer. Also measured on B's hits (does the message break known facts).

    python -m experiments.b4_latent_vs_text --config configs/b4.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time

import numpy as np
import yaml

from lab import align, models
from lab.data import counterfact as cf
from lab.extract import load_cache
from lab.metrics import bootstrap_mean_ci, normalize
from experiments.m1_platos_key import cache_dir, excluded_ids
from lab.runs import Logger, dump, make_run_dir
from lab.swaps import run_patched

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def quantise(Z, lo, hi, q):
    if q is None:
        return Z
    levels = 2 ** q - 1
    t = np.clip((Z - lo) / (hi - lo), 0, 1)
    return lo + np.round(t * levels) / levels * (hi - lo)


def answer_text(cont):
    c = cont.strip()
    c = re.split(r"[,.;:\n(]| and | which | who | is | was ", c)[0].strip()
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/b4.yaml")
    ap.add_argument("--split", default="test", help="'val' for a code check that leaves test untouched")
    ap.add_argument("--pairs", default=None, help="debug: comma list donor__recipient")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    run_dir = make_run_dir(cfg, os.path.join(ROOT, "runs", f"{cfg['date']}_{cfg['name']}"))
    log = Logger(os.path.join(run_dir, "log.txt"))
    m1 = os.path.join(ROOT, cfg["m1_run"])
    m1cfg = yaml.safe_load(open(os.path.join(m1, "config.yaml")))
    facts = cf.read_jsonl(os.path.join(ROOT, m1cfg["dataset"]["facts_path"]))
    sel = set(json.load(open(os.path.join(m1, "selection.json")))["relations"])
    cache = lambda m: cache_dir(m1cfg, m)  # noqa: E731
    split = np.array([f["split"] for f in facts])
    rel = np.array([f["relation"] for f in facts])
    in_sel = np.array([r in sel for r in rel])
    in_sel[list(excluded_ids(m1))] = False
    metas = {m: json.load(open(os.path.join(cache(m), "meta.json"))) for m in m1cfg["models"]}
    recall = {m: np.array(metas[m]["recall"], bool) for m in metas}
    rng = np.random.default_rng(cfg["seed"])
    results = {}
    for B in m1cfg["models"]:
        model = None
        for A in [a for a in m1cfg["models"] if a != B]:
            key = f"{A}__{B}"
            if (args.pairs and key not in args.pairs.split(",")) or (not args.pairs and cfg.get("recipients")
                                                                         and B not in cfg["recipients"]):
                continue
            path = os.path.join(run_dir, f"{key}.json")
            if os.path.exists(path):
                results[key] = json.load(open(path))
                continue
            if model is None:
                model, tok = models.load(B)
                VB = len(tok)
            t0 = time.time()
            lA, lB = json.load(open(os.path.join(m1, "sweep", f"{key}.json")))["chosen"]
            SA = load_cache(cache(A), "subj", layers=[lA])[0][0].astype(np.float64)
            SB = load_cache(cache(B), "subj", layers=[lB])[0][0].astype(np.float64)
            tr = np.where(recall[A] & recall[B] & in_sel & (split == "train"))[0]
            mp = align.fit_procrustes(SA[tr], SB[tr])
            trA = np.where(in_sel & (split == "train"))[0]  # PCA codebook: all of A's train states
            mu = SA[trA].mean(0)
            Vt = align.svd_robust(SA[trA] - mu)[2]
            targets = np.where(in_sel & (split == args.split) & recall[A] & ~recall[B])[0]
            if cfg.get("max_targets") and len(targets) > cfg["max_targets"]:
                targets = np.sort(rng.choice(targets, size=cfg["max_targets"], replace=False))
            hitsB = np.where(in_sel & (split == args.split) & recall[A] & recall[B])[0]
            hitsB = rng.choice(hitsB, size=min(len(hitsB), cfg["n_harm"]), replace=False)
            out = dict(layers=[lA, lB], n_target=len(targets), n_harm=len(hitsB), latent={}, text={})
            for setname, ids in [("B_miss", targets), ("B_hit", hitsB)]:
                prompts = [facts[i]["prompt"] for i in ids]
                gold = [facts[i]["answer"] for i in ids]
                pos = [metas[B]["subj_pos"][i] for i in ids]
                groups = [facts[i]["subject"] for i in ids]
                lat = {}
                for k in cfg["ks"]:
                    P = Vt[:k]
                    Ztr = (SA[trA] - mu) @ P.T
                    lo, hi = np.percentile(Ztr, 0.5, axis=0), np.percentile(Ztr, 99.5, axis=0)
                    Z = (SA[ids] - mu) @ P.T
                    for q in cfg["qs"]:
                        rec = mu + quantise(Z, lo, hi, q) @ P
                        h, _, _ = run_patched(model, tok, prompts, pos, list(mp(rec)), lB, gold, cfg["batch_size"])
                        bits = k * (q if q else 16)
                        lat[f"k{k}_q{q}"] = dict(bits=bits, **bootstrap_mean_ci(h, groups, n_boot=cfg["n_boot"]))
                h, _, _ = run_patched(model, tok, prompts, pos, list(mp(SA[ids])), lB, gold, cfg["batch_size"])
                lat["full"] = dict(bits=SA.shape[1] * 16, **bootstrap_mean_ci(h, groups, n_boot=cfg["n_boot"]))
                # latent-channel controls (added after val debug): the recipient's prompt still names the subject,
                # so overwriting the subject state alone already repairs some misses (cf. B2)
                trB = np.where(recall[B] & in_sel & (split == "train"))[0]
                h, _, _ = run_patched(model, tok, prompts, pos, [SB[trB].mean(0)] * len(ids), lB, gold, cfg["batch_size"])
                lat["ctrl_mean_key"] = dict(bits=0, **bootstrap_mean_ci(h, groups, n_boot=cfg["n_boot"]))
                rr = align.fit_random_rotation(SA[tr], SB[tr], np.random.default_rng(cfg["seed"]))
                h, _, _ = run_patched(model, tok, prompts, pos, list(rr(SA[ids])), lB, gold, cfg["batch_size"])
                lat["ctrl_random_rot_full"] = dict(bits=SA.shape[1] * 16, **bootstrap_mean_ci(h, groups, n_boot=cfg["n_boot"]))
                out["latent"][setname] = lat
                # text channel
                txt = {}
                msgs = [answer_text(metas[A]["continuation"][i]) for i in ids]
                others = []
                for i in ids:
                    c = [facts[j]["answer"] for j in np.where(in_sel & (rel == rel[i]))[0]
                         if normalize(facts[j]["answer"]) != normalize(facts[i]["answer"])]
                    others.append(c[rng.integers(len(c))])
                first_tok = [tok.decode(tok(" " + m, add_special_tokens=False)["input_ids"][:1]).strip() for m in msgs]
                for name, hint in [("answer", msgs), ("answer_first_token", first_tok), ("wrong_answer_ctrl", others)]:
                    pr = [f"{hh}. {p}" for hh, p in zip(hint, prompts)]
                    ntok = np.mean([len(tok(" " + hh + ".", add_special_tokens=False)["input_ids"]) for hh in hint])
                    h, hw, _ = run_patched(model, tok, pr, [0] * len(pr), [None] * len(pr), 1, gold, cfg["batch_size"],
                                           extra_answers=others)
                    txt[name] = dict(bits=float(ntok * math.log2(VB)), mean_tokens=float(ntok),
                                     **bootstrap_mean_ci(h, groups, n_boot=cfg["n_boot"]))
                    if name == "wrong_answer_ctrl":  # how often B repeats the wrong hint
                        txt[name]["copied_wrong_hint"] = bootstrap_mean_ci(hw.astype(float), groups, n_boot=cfg["n_boot"])
                out["text"][setname] = txt
            dump(out, path)
            results[key] = out
            L = out["latent"]["B_miss"]
            T = out["text"]["B_miss"]
            log(f"[b4] {key} n={len(targets)} latent: " + " ".join(f"{k}={v['mean']:.2f}@{v['bits']}b" for k, v in L.items())
                + " | text: " + " ".join(f"{k}={v['mean']:.2f}@{v['bits']:.0f}b" for k, v in T.items()) + f" ({time.time() - t0:.0f}s)")
        if model is not None:
            del model
    dump(results, os.path.join(run_dir, "results.json"))


if __name__ == "__main__":
    main()
