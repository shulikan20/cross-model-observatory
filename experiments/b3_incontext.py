"""Backlog 3: can a fact a teacher model read in its context travel to a student through the rotated subject state?

Teacher A reads  "<S> is a citizen of Y. <S> is a citizen of"  -> we take A's state at the last token of the
second <S> mention (layer lA). Student B gets only the query "<S> is a citizen of" with its subject state at
layer lB replaced by map_AB(that state). Success = B outputs Y (the in-context answer).
Labels (data labels only): true / counterfactual / invented (see lab/data/incontext.py).

Conditions on the student:
  no_patch          B's own answer to the bare query
  transfer_ctx      map(z_A with context)
  transfer_noctx    map(z_A without context)        control: what the bare-subject key alone carries
  random_ctx        random-rotation map of z_A with context   control
References:
  self_ctx_A        A's own context state into A's bare query (same model, A's own layer): does the
                    subject state carry the in-context answer at all?
Maps and layers are M1's (fit on context-free states of facts both models recall; layers chosen on M1 val).

    python -m experiments.b3_incontext --config configs/b3.yaml
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import time

import numpy as np
import yaml

from lab import align, models
from lab.data import counterfact as cf
from lab.data import incontext as ic
from lab.extract import extract, load_cache
from lab.metrics import bootstrap_mean_ci
from experiments.m1_platos_key import cache_dir, excluded_ids
from lab.runs import Logger, dump, make_run_dir
from lab.swaps import run_patched

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/b3.yaml")
    ap.add_argument("--split", default="test", help="subjects come from this split; 'val' for a code check")
    ap.add_argument("--students", default=None, help="debug: comma list of students")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    run_dir = make_run_dir(cfg, os.path.join(ROOT, "runs", f"{cfg['date']}_{cfg['name']}"))
    log = Logger(os.path.join(run_dir, "log.txt"))
    m1 = os.path.join(ROOT, cfg["m1_run"])
    m1cfg = yaml.safe_load(open(os.path.join(m1, "config.yaml")))
    facts = cf.read_jsonl(os.path.join(ROOT, m1cfg["dataset"]["facts_path"]))
    sel = json.load(open(os.path.join(m1, "selection.json")))["relations"]
    rels = [r for r in cfg["relations"] if r in sel]
    ms = m1cfg["models"]
    m1cache = lambda m: cache_dir(m1cfg, m)  # noqa: E731
    answers = {r: [a for a, _ in collections.Counter(f["answer"] for f in facts if f["relation"] == r).most_common(30)]
               for r in rels}
    # subjects only from the evaluation split: the M1 maps were fit on train-split subjects
    split_facts = [f for f in facts if f["split"] == args.split and f["id"] not in excluded_ids(m1)]
    items = ic.build(split_facts, cf.ensure_raw(), rels, cfg["n_per_label_rel"], cfg["seed"], answers)
    for i, x in enumerate(items):
        x["id"] = i
    cf.write_jsonl(items, os.path.join(run_dir, "items.jsonl"))
    ctx_facts = [dict(id=x["id"], prompt=x["context_prompt"], subj_start=x["ctx_subj_start"],
                      subj_end=x["ctx_subj_end"], answer=x["answer"]) for x in items]
    q_facts = [dict(id=x["id"], prompt=x["query"], subj_start=x["subj_start"], subj_end=x["subj_end"],
                    answer=x["answer"]) for x in items]
    cache = lambda m, kind: os.path.join(ROOT, "cache", "b3", f"{cfg['name']}_{args.split}_{len(items)}", m, kind)  # noqa: E731
    for m in ms:
        extract(m, ctx_facts, cache(m, "ctx"), batch_size=64, log=log)
        extract(m, q_facts, cache(m, "query"), batch_size=64, log=log)
    labels = np.array([x["label"] for x in items])
    groups = [x["subject"] for x in items]
    res = dict(n_items=len(items), relations=rels, teacher_reads_context={}, bare_query_acc={}, pairs={}, self={})
    for m in ms:
        rc = np.array(json.load(open(os.path.join(cache(m, "ctx"), "meta.json")))["recall"])
        rq = np.array(json.load(open(os.path.join(cache(m, "query"), "meta.json")))["recall"])
        res["teacher_reads_context"][m] = {l: float(rc[labels == l].mean()) for l in ("true", "counterfactual", "invented")}
        res["bare_query_acc"][m] = {l: float(rq[labels == l].mean()) for l in ("true", "counterfactual", "invented")}
    log("[b3] teacher follows context:", res["teacher_reads_context"])
    log("[b3] bare query acc (in-context answer):", res["bare_query_acc"])

    def summarise(h, mask):
        out = {}
        for l in ("true", "counterfactual", "invented"):
            mm = mask & (labels == l)
            out[l] = bootstrap_mean_ci(h[mm], [g for g, k in zip(groups, mm) if k], n_boot=cfg["n_boot"])
        return out

    for B in ms:
        if args.students and B not in args.students.split(","):
            continue
        out_path = os.path.join(run_dir, f"student_{B}.json")
        if os.path.exists(out_path):
            res["pairs"].update(json.load(open(out_path))["pairs"])
            res["self"].update(json.load(open(out_path))["self"])
            continue
        t0 = time.time()
        model, tok = models.load(B)
        metaB = json.load(open(os.path.join(cache(B, "query"), "meta.json")))
        pos = metaB["subj_pos"]
        prompts = [x["query"] for x in items]
        ans = [x["answer"] for x in items]
        recB = np.array(json.load(open(os.path.join(m1cache(B), "meta.json")))["recall"], bool)
        selfB = json.load(open(os.path.join(m1, "sweep", f"selfswap__{B}.json")))["best_layer"]
        out = dict(pairs={}, self={})
        # self reference: B's own context state into its bare query at its best self-swap layer
        zc = load_cache(cache(B, "ctx"), "subj", layers=[selfB])[0][0].astype(np.float64)
        h, _, _ = run_patched(model, tok, prompts, pos, list(zc), selfB, ans, cfg["batch_size"])
        h0 = np.array(metaB["recall"], bool)
        # "ctx_valid": the model itself followed the context when it had it
        valid_self = np.array(json.load(open(os.path.join(cache(B, "ctx"), "meta.json")))["recall"], bool)
        out["self"][B] = dict(layer=selfB, self_ctx=summarise(h.astype(int), valid_self),
                              no_patch=summarise(h0.astype(int), valid_self))
        for A in [a for a in ms if a != B]:
            lA, lB = json.load(open(os.path.join(m1, "sweep", f"{A}__{B}.json")))["chosen"]
            recA = np.array(json.load(open(os.path.join(m1cache(A), "meta.json")))["recall"], bool)
            S_A = load_cache(m1cache(A), "subj", layers=[lA])[0][0].astype(np.float64)
            S_B = load_cache(m1cache(B), "subj", layers=[lB])[0][0].astype(np.float64)
            in_sel = np.array([f["relation"] in sel for f in facts])
            in_sel[list(excluded_ids(m1))] = False
            split = np.array([f["split"] for f in facts])
            tr = np.where(recA & recB & in_sel & (split == "train"))[0]
            mp = align.fit_procrustes(S_A[tr], S_B[tr])
            rr = align.fit_random_rotation(S_A[tr], S_B[tr], np.random.default_rng(cfg["seed"]))
            zA_ctx = load_cache(cache(A, "ctx"), "subj", layers=[lA])[0][0].astype(np.float64)
            zA_q = load_cache(cache(A, "query"), "subj", layers=[lA])[0][0].astype(np.float64)
            validA = np.array(json.load(open(os.path.join(cache(A, "ctx"), "meta.json")))["recall"], bool)
            conds = {"transfer_ctx": mp(zA_ctx), "transfer_noctx": mp(zA_q), "random_ctx": rr(zA_ctx)}
            hits = {"no_patch": h0.astype(int)}
            for name, V in conds.items():
                hh, _, _ = run_patched(model, tok, prompts, pos, list(V), lB, ans, cfg["batch_size"])
                hits[name] = hh.astype(int)
            out["pairs"][f"{A}__{B}"] = dict(layers=[lA, lB], n_teacher_followed=int(validA.sum()),
                                            acc={k: summarise(v, validA) for k, v in hits.items()})
            log(f"[b3] {A}->{B} " + " | ".join(
                f"{k}: " + " ".join(f"{l[:3]}={out['pairs'][f'{A}__{B}']['acc'][k][l]['mean']:.3f}"
                                    for l in ('true', 'counterfactual', 'invented')) for k in hits))
        log(f"[b3] self {B}: " + " ".join(f"{l[:3]}={out['self'][B]['self_ctx'][l]['mean']:.3f}"
                                          for l in ('true', 'counterfactual', 'invented')) + f" ({time.time() - t0:.0f}s)")
        dump(out, out_path)
        res["pairs"].update(out["pairs"])
        res["self"].update(out["self"])
        del model
    dump(res, os.path.join(run_dir, "results.json"))


if __name__ == "__main__":
    main()
