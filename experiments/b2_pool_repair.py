"""Backlog 2 (+ M1 dark memories): pool rotated subject states from several donors into one recipient.

For each recipient B and each held-out fact S, the recipient's own subject state for S (at a
common recipient layer lB) is replaced by:
  donor_<A>       map_A(z_A(S))                       one donor
  pool3           mean over the 3 donors              (donors' correctness unknown: realistic)
  pool3_self      mean over 3 mapped donors + z_B(S)
  pool_oracle     mean over donors that recall S      (uses labels: upper-bound reference only)
  ctrl_random     mean over donors of random-rotation maps
  ctrl_other_subj pool3 built from another subject S' of the same relation (gold = S's answer)
  ctrl_mean_key   recipient train-mean key
Accuracy is measured against S's own answer, on all test facts, on B's misses and on B's hits (harm).

Compared with text-level ensembles from the cached greedy answers: B alone, best single model,
majority vote of the 4 models. Compute is reported in forward FLOPs (2 * params * tokens).
Dark memories: B misses whose gold answer B ranks first among <= 30 relation candidates
(teacher-forced log-prob), as in Plato's Key's ranking criterion.
Disagreement: does the spread of the 3 mapped donor states predict B's errors (AUROC)?

    python -m experiments.b2_pool_repair --config configs/b2.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter

import numpy as np
import yaml

from lab import align, models
from lab.data import counterfact as cf
from lab.extract import load_cache
from lab.metrics import bootstrap_mean_ci, matches, normalize
from lab.probes import auc_ci
from experiments.m1_platos_key import cache_dir, excluded_ids
from lab.runs import Logger, dump, make_run_dir
from lab.score import candidate_logprobs
from lab.swaps import run_patched

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PARAMS = {"qwen1.5b": 1.54e9, "smollm1.7b": 1.71e9, "olmo1b": 1.48e9, "qwen3b": 3.09e9}


def first_word(cont):
    c = re.sub(r"^(the|a|an)\s+", "", normalize(cont))
    m = re.match(r"[\w\-']+", c)
    return m.group(0) if m else c[:10]


def vote(conts, gold):
    """Majority over models' greedy answers. Returns 1, 0, or 0.5 (tie between gold and a wrong answer)."""
    g = sum(matches(c, gold) for c in conts)
    wrong = Counter(first_word(c) for c in conts if not matches(c, gold))
    w = max(wrong.values()) if wrong else 0
    return 1.0 if g > w else (0.5 if g == w and g > 0 else 0.0)


def common_layers(m1, B, donors):
    grids = {}
    for A in donors:
        g = json.load(open(os.path.join(m1, "sweep", f"{A}__{B}.json")))["grid"]
        grids[A] = {tuple(map(int, k.split(","))): v for k, v in g.items()}
    cols = set.intersection(*[{b for _, b in g} for g in grids.values()])
    score = {b: np.mean([max(v for (a, bb), v in grids[A].items() if bb == b) for A in donors]) for b in cols}
    lB = max(score, key=score.get)
    lA = {A: max(((a, v) for (a, bb), v in grids[A].items() if bb == lB), key=lambda t: t[1])[0] for A in donors}
    return lB, lA, float(score[lB])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/b2.yaml")
    ap.add_argument("--split", default="test", help="'val' for a code check that leaves test untouched")
    ap.add_argument("--max-n", type=int, default=None, help="debug: cap the number of facts")
    ap.add_argument("--recipients", default=None, help="debug: comma list of recipients")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    run_dir = make_run_dir(cfg, os.path.join(ROOT, "runs", f"{cfg['date']}_{cfg['name']}"))
    log = Logger(os.path.join(run_dir, "log.txt"))
    m1 = os.path.join(ROOT, cfg["m1_run"])
    m1cfg = yaml.safe_load(open(os.path.join(m1, "config.yaml")))
    facts = cf.read_jsonl(os.path.join(ROOT, m1cfg["dataset"]["facts_path"]))
    sel = set(json.load(open(os.path.join(m1, "selection.json")))["relations"])
    cache = lambda m: cache_dir(m1cfg, m)  # noqa: E731
    ms = m1cfg["models"]
    split = np.array([f["split"] for f in facts])
    rel = np.array([f["relation"] for f in facts])
    in_sel = np.array([r in sel for r in rel])
    in_sel[list(excluded_ids(m1))] = False
    metas = {m: json.load(open(os.path.join(cache(m), "meta.json"))) for m in ms}
    recall = {m: np.array(metas[m]["recall"], bool) for m in ms}
    test = np.where(in_sel & (split == args.split))[0]
    max_n = args.max_n or cfg.get("max_n")
    if max_n:
        test = np.random.default_rng(cfg["seed"]).permutation(test)[: max_n]
        test.sort()
    rng = np.random.default_rng(cfg["seed"])
    # other-subject partner for the control: same relation, different answer
    partner = {}
    for i in test:
        c = [j for j in test if rel[j] == rel[i] and normalize(facts[j]["answer"]) != normalize(facts[i]["answer"])]
        partner[i] = int(c[rng.integers(len(c))]) if c else int(i)
    partner = np.array([partner[i] for i in test])
    gold = [facts[i]["answer"] for i in test]
    results = {}
    # ---- text-level ensembles (cache only)
    conts = {m: [metas[m]["continuation"][i] for i in test] for m in ms}
    ens = {m: float(recall[m][test].mean()) for m in ms}
    ens["majority_vote_4"] = float(np.mean([vote([conts[m][k] for m in ms], gold[k]) for k in range(len(test))]))
    ens["any_correct_4 (oracle)"] = float(np.mean(np.any([recall[m][test] for m in ms], 0)))
    results["text_ensembles_test_acc"] = ens
    log(f"[b2] test facts {len(test)}; text ensembles {ens}")
    for B in ms:
        if args.recipients and B not in args.recipients.split(","):
            continue
        out_path = os.path.join(run_dir, f"recipient_{B}.json")
        if os.path.exists(out_path):
            results[B] = json.load(open(out_path))
            continue
        t0 = time.time()
        donors = [m for m in ms if m != B]
        lB, lA, val_score = common_layers(m1, B, donors)
        SB, _ = load_cache(cache(B), "subj", layers=[lB])
        SB = SB[0].astype(np.float64)
        mapped, rnd = {}, {}
        for A in donors:
            SA, _ = load_cache(cache(A), "subj", layers=[lA[A]])
            SA = SA[0].astype(np.float64)
            tr = np.where(recall[A] & recall[B] & in_sel & (split == "train"))[0]
            mp = align.fit_procrustes(SA[tr], SB[tr])
            rr = align.fit_random_rotation(SA[tr], SB[tr], np.random.default_rng(cfg["seed"]))
            mapped[A] = mp(SA[test])
            mapped[A + "_partner"] = mp(SA[partner])
            rnd[A] = rr(SA[test])
        trB = np.where(recall[B] & in_sel & (split == "train"))[0]
        conds = {f"donor_{A}": mapped[A] for A in donors}
        conds["pool3"] = np.mean([mapped[A] for A in donors], 0)
        conds["pool3_self"] = np.mean([mapped[A] for A in donors] + [SB[test]], 0)
        orc = []
        for k, i in enumerate(test):
            ok = [mapped[A][k] for A in donors if recall[A][i]]
            orc.append(np.mean(ok, 0) if ok else None)
        conds["pool_oracle"] = orc
        conds["ctrl_random"] = np.mean([rnd[A] for A in donors], 0)
        conds["ctrl_other_subj"] = np.mean([mapped[A + "_partner"] for A in donors], 0)
        conds["ctrl_mean_key"] = np.repeat(SB[trB].mean(0)[None], len(test), 0)
        model, tok = models.load(B)
        pos = [metas[B]["subj_pos"][i] for i in test]
        prompts = [facts[i]["prompt"] for i in test]
        hits = {"no_patch": recall[B][test].astype(int)}
        for name, V in conds.items():
            vecs = [None if v is None else v for v in V]
            h, _, _ = run_patched(model, tok, prompts, pos, vecs, lB, gold, cfg["batch_size"])
            hits[name] = h.astype(int)
        # dark memories: rank gold among candidates for B misses
        miss = np.where(~recall[B][test])[0]
        ans_by_rel = {r: [a for a, _ in Counter(facts[j]["answer"] for j in np.where(in_sel & (rel == r))[0]).most_common()]
                      for r in sel}
        P, C, owner = [], [], []
        for k in miss:
            i = test[k]
            cands = [gold[k]] + [a for a in ans_by_rel[rel[i]] if normalize(a) != normalize(gold[k])][: cfg["n_candidates"] - 1]
            for c in cands:
                P.append(prompts[k])
                C.append(c)
                owner.append(k)
        lp = candidate_logprobs(model, tok, P, C, cfg["batch_size"])
        owner = np.array(owner)
        dark = np.zeros(len(test), bool)
        for k in miss:
            s = lp[owner == k]
            dark[k] = s[0] >= s.max()
        del model
        any_donor = np.any([recall[A][test] for A in donors], 0)
        subsets = {"all": np.ones(len(test), bool), "B_hit": recall[B][test], "B_miss": ~recall[B][test],
                   "B_miss_donor_knows": ~recall[B][test] & any_donor, "dark": dark,
                   "dark_donor_knows": dark & any_donor}
        res = dict(recipient=B, lB=lB, lA=lA, val_mean_best_transfer=val_score, n_test=len(test),
                   subset_sizes={k: int(v.sum()) for k, v in subsets.items()}, acc={})
        groups = [facts[i]["subject"] for i in test]
        for sname, m in subsets.items():
            g = [x for x, mm in zip(groups, m) if mm]
            res["acc"][sname] = {c: bootstrap_mean_ci(h[m], g, n_boot=cfg["n_boot"]) for c, h in hits.items()}
            # effect over the strongest control (the prompt still names the subject, so controls are not ~0)
            ctrls = ["ctrl_random", "ctrl_other_subj", "ctrl_mean_key"]
            best_c = max(ctrls, key=lambda c: hits[c][m].mean() if m.any() else 0)
            res.setdefault("minus_best_ctrl", {})[sname] = dict(best_ctrl=best_c, **{
                c: bootstrap_mean_ci((hits[c] - hits[best_c])[m].astype(float), g, n_boot=cfg["n_boot"])
                for c in hits if c.startswith(("donor_", "pool"))})
        # disagreement between mapped donor states as an error detector for B (and for pool3)
        M = np.stack([mapped[A] for A in donors])  # (3, n, d)
        spread = np.linalg.norm(M - M.mean(0), axis=2).mean(0) / np.linalg.norm(SB[trB] - SB[trB].mean(0), axis=1).mean()
        text_dis = np.array([len({first_word(conts[A][k]) for A in donors}) for k in range(len(test))]) + 1e-6 * rng.standard_normal(len(test))
        res["disagreement_auc"] = {
            "state_spread->B_error": auc_ci(~recall[B][test], spread, n_boot=cfg["n_boot"]),
            "text_distinct_answers->B_error": auc_ci(~recall[B][test], text_dis, n_boot=cfg["n_boot"]),
            "state_spread->pool3_error": auc_ci(hits["pool3"] == 0, spread, n_boot=cfg["n_boot"]),
        }
        # matched compute (forward FLOPs per fact, prompt T + ~3 generated tokens)
        T = np.mean([len(tok(p)["input_ids"]) for p in prompts]) + 3
        res["flops_per_fact"] = dict(
            pool3=float(2 * T * (PARAMS[B] + sum(PARAMS[A] * lA[A] / metas[A]["n_layers"] for A in donors))),
            vote4=float(2 * T * sum(PARAMS[m] for m in ms)))
        dump(res, out_path)
        results[B] = res
        log(f"[b2] {B} lB={lB} lA={lA} sizes={res['subset_sizes']} ({time.time() - t0:.0f}s)")
        for sname in ["all", "B_miss_donor_knows", "dark_donor_knows", "B_hit"]:
            log(f"   {sname}: " + " ".join(f"{c}={v['mean']:.3f}" for c, v in res["acc"][sname].items()))
        log("   disagreement AUROC: " + " ".join(f"{k}={v['auc']:.3f}" for k, v in res["disagreement_auc"].items()))
    dump(results, os.path.join(run_dir, "results.json"))


if __name__ == "__main__":
    main()
