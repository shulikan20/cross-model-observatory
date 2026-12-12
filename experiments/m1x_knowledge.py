"""M1-X: do deep donor subject states carry retrieved knowledge or only subject identity?

(1) donor-only facts: source S' recalled by donor A but not by recipient B.
(2) cross-relation states: donor state for S' computed under a foreign relation-X prompt with
    pre-subject context, planted into B's relation-Y prompt; success = S''s Y-answer.
Donor layers fixed by rule: mid = round(0.4 L_A), deep = round(0.85 L_A), plus the M1-chosen layer.
Recipient layer = M1-chosen lB. Test split, run once. See FINDINGS 2026-12-11 "M1-X pre-registration".

    python -m experiments.m1x_knowledge --config configs/m1x.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import yaml

from experiments.m1_platos_key import cache_dir, excluded_ids
from lab import align, models
from lab.data import counterfact as cf
from lab.extract import extract, load_cache
from lab.metrics import bootstrap_mean_ci, normalize
from lab.runs import Logger, dump, make_run_dir
from lab.score import candidate_logprobs
from lab.swaps import build_swaps, run_patched

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PREFIX_RELS = ["P36", "P37", "P364"]  # templates with context before the subject


def cross_relation(rel, fid):
    if rel in PREFIX_RELS:
        others = [r for r in PREFIX_RELS if r != rel]
        return others[fid % len(others)]
    return PREFIX_RELS[fid % len(PREFIX_RELS)]


def donor_only_swaps(facts, src_ids, tgt_ids, rng):
    """Each source S' (donor-only fact) gets one target S: same relation, different answer/subject, no leak."""
    from lab.data.counterfact import leaks
    by_rel = {}
    for t in sorted(tgt_ids):
        by_rel.setdefault(facts[t]["relation"], []).append(t)
    out = []
    for s in sorted(src_ids):
        fs = facts[s]
        c = [t for t in by_rel.get(fs["relation"], []) if normalize(facts[t]["answer"]) != normalize(fs["answer"])
             and normalize(facts[t]["subject"]) != normalize(fs["subject"]) and not leaks(fs["answer"], facts[t]["prompt"])]
        if c:
            out.append((int(c[rng.integers(len(c))]), s))  # (target prompt S, source S')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/m1x.yaml")
    ap.add_argument("--pairs", default=None, help="comma list donor__recipient (debug)")
    ap.add_argument("--extract-only", action="store_true", help="only build the cross-prompt caches")
    ap.add_argument("--split", default="test", help="'val' for a debug run that leaves test untouched")
    ap.add_argument("--limit", type=int, default=0, help="debug: seeded subsample of eval facts")
    ap.add_argument("--set", action="append", default=[], help="debug: override cfg key=value (yaml)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    run_dir = make_run_dir(cfg, os.path.join(ROOT, "runs", f"{cfg['date']}_{cfg['name']}"))
    log = Logger(os.path.join(run_dir, "log.txt"))
    m1 = os.path.join(ROOT, cfg["m1_run"])
    m1cfg = yaml.safe_load(open(os.path.join(m1, "config.yaml")))
    facts = cf.read_jsonl(os.path.join(ROOT, m1cfg["dataset"]["facts_path"]))
    sel = set(json.load(open(os.path.join(m1, "selection.json")))["relations"])
    bad = excluded_ids(m1)
    ms = m1cfg["models"]
    metas = {m: json.load(open(os.path.join(cache_dir(m1cfg, m), "meta.json"))) for m in ms}
    recall = {m: np.array(metas[m]["recall"], bool) for m in ms}
    split = np.array([f["split"] for f in facts])
    ok = np.array([f["relation"] in sel and f["id"] not in bad for f in facts])
    test_ids = np.where(ok & (split == args.split))[0]
    # X-answer lookup for leakage (subjects present under several relations)
    ans_by = {(normalize(f["subject"]), f["relation"]): f["answer"] for f in facts}
    # cross-relation prompts for every test fact
    xf = []
    for i in test_ids:
        f = facts[i]
        X = cross_relation(f["relation"], int(i))
        t = cf.CANONICAL_TEMPLATES[X]
        s0 = t.index("{}")
        xf.append(dict(id=int(i), prompt=t.format(f["subject"]), subj_start=s0, subj_end=s0 + len(f["subject"]),
                       answer=ans_by.get((normalize(f["subject"]), X), "<none>"), x_relation=X))
    xcache = lambda m: os.path.join(ROOT, "cache", "m1x", m1cfg["dataset"]["facts_sha256"][:12] + "_" + args.split, m)  # noqa: E731
    for m in ms:
        extract(m, xf, xcache(m), batch_size=64, log=log)
    if args.extract_only:
        return
    xrow = {x["id"]: k for k, x in enumerate(xf)}
    if args.limit:
        test_ids = np.sort(np.random.default_rng(1).choice(test_ids, min(args.limit, len(test_ids)), replace=False))
    xmeta = {m: json.load(open(os.path.join(xcache(m), "meta.json"))) for m in ms}

    def first_word(c):
        w = normalize(c).split()
        return w[0] if w else "<none>"
    rel = np.array([f["relation"] for f in facts])
    from collections import Counter
    ans_by_rel = {r: [a for a, _ in Counter(facts[j]["answer"] for j in np.where(ok & (rel == r))[0]).most_common()]
                  for r in sel}

    def dark_flags(model, tok, B):
        """For every eval fact B misses: does B rank the gold answer first among n_candidates relation answers
        (teacher-forced, unpatched prompt)? 'dark' = half-known; else truly unknown (phase-2 addition)."""
        path = os.path.join(run_dir, f"dark_{B}.json")
        if os.path.exists(path):
            return {int(k): v for k, v in json.load(open(path)).items()}
        miss = [int(i) for i in test_ids if not recall[B][i]]
        P, C, owner = [], [], []
        for i in miss:
            g = facts[i]["answer"]
            cands = [g] + [a for a in ans_by_rel[facts[i]["relation"]] if normalize(a) != normalize(g)][: cfg["n_candidates"] - 1]
            P += [facts[i]["prompt"]] * len(cands)
            C += cands
            owner += [i] * len(cands)
        lp = candidate_logprobs(model, tok, P, C, cfg["batch_size"])
        owner = np.array(owner)
        out = {i: bool(lp[owner == i][0] >= lp[owner == i].max()) for i in miss}
        dump({str(k): v for k, v in out.items()}, path)
        log(f"[m1x] dark flags {B}: {sum(out.values())}/{len(out)} misses rank gold first")
        return out
    results = {}
    for B in ms:
        model = None
        dark = None
        for A in [a for a in ms if a != B]:
            key = f"{A}__{B}"
            if args.pairs and key not in args.pairs.split(","):
                continue
            path = os.path.join(run_dir, f"{key}.json")
            if os.path.exists(path):
                results[key] = json.load(open(path))
                continue
            if model is None:
                model, tok = models.load(B)
                dark = dark_flags(model, tok, B)
            t0 = time.time()
            LA = metas[A]["n_layers"]
            chosenA, lB = json.load(open(os.path.join(m1, "sweep", f"{key}.json")))["chosen"]
            layers = {"mid": int(round(0.4 * LA)), "deep": int(round(0.85 * LA)), "chosen": int(chosenA)}
            tr = np.where(ok & (split == "train") & recall[A] & recall[B])[0]
            SB = load_cache(cache_dir(m1cfg, B), "subj", layers=[lB])[0][0].astype(np.float64)
            # cross-layer self-swap control (phase 2): B's own state from a deep layer of B, raw and
            # Procrustes-mapped onto lB, to separate a layer effect from a donor effect
            lBd = int(round(cfg["self_deep_frac"] * metas[B]["n_layers"]))
            SBd = load_cache(cache_dir(m1cfg, B), "subj", layers=[lBd])[0][0].astype(np.float64)
            XB = load_cache(xcache(B), "subj", layers=[lB])[0][0].astype(np.float64)
            maps, SA, XA = {}, {}, {}
            for nm, l in layers.items():
                SA[nm] = load_cache(cache_dir(m1cfg, A), "subj", layers=[l])[0][0].astype(np.float64)
                XA[nm] = load_cache(xcache(A), "subj", layers=[l])[0][0].astype(np.float64)
                maps[nm] = align.fit_procrustes(SA[nm][tr], SB[tr])
            map_self_deep = align.fit_procrustes(SBd[tr], SB[tr])
            rnd = align.fit_random_rotation(SA["deep"][tr], SB[tr], np.random.default_rng(cfg["seed"]))
            mu_B = SB[tr].mean(0)
            rng = np.random.default_rng(cfg["seed"] + 7)
            both_test = {int(i) for i in test_ids if recall[A][i] and recall[B][i]}
            ref = build_swaps(facts, both_test, args.split, rng)  # (S target, S' source), both recall S'
            if cfg.get("max_both") and len(ref) > cfg["max_both"]:  # runtime cap, fixed before test (D-018)
                ref = [ref[k] for k in sorted(rng.choice(len(ref), cfg["max_both"], replace=False))]
            don_src = {int(i) for i in test_ids if recall[A][i] and not recall[B][i]}
            tgt = {int(i) for i in test_ids if recall[B][i]}
            don = donor_only_swaps(facts, don_src, tgt, rng)
            rows = []  # (set, cond, S, S', vec, answer)

            def add(setname, cond, swaps, vec_fn, answer_fn=lambda s, t: facts[t]["answer"]):
                for s, t in swaps:
                    rows.append((setname, cond, s, t, vec_fn(t), answer_fn(s, t)))
            for setname, sw in [("donor_only", don), ("both_recall", ref)]:
                for nm in layers:
                    add(setname, f"same_{nm}", sw, lambda t, nm=nm: maps[nm](SA[nm][t:t + 1])[0])
                add(setname, "ctrl_random_deep", sw, lambda t: rnd(SA["deep"][t:t + 1])[0])
                add(setname, "ctrl_mean_key", sw, lambda t: mu_B)
            add("both_recall", "self_same", ref, lambda t: SB[t])
            # recipient's own state for S' (which it fails to recall): separates donor knowledge from
            # latent recipient knowledge released by a clean subject state (added after val debug, before test)
            add("donor_only", "self_same", don, lambda t: SB[t])
            for setname, sw in [("donor_only", don), ("both_recall", ref)]:
                add(setname, "self_deep_map", sw, lambda t: map_self_deep(SBd[t:t + 1])[0])
                add(setname, "self_deep_raw", sw, lambda t: SBd[t])
            add("both_recall", "self_cross", ref, lambda t: XB[xrow[t]])
            for nm in layers:
                add("both_recall", f"cross_{nm}", ref, lambda t, nm=nm: maps[nm](XA[nm][xrow[t]:xrow[t] + 1])[0])
            prompts = [facts[s]["prompt"] for _, _, s, _, _, _ in rows]
            pos = [metas[B]["subj_pos"][s] for _, _, s, _, _, _ in rows]
            ans = [a for *_, a in rows]
            # leak target: the donor's own greedy first word on the X prompt for S' (CounterFact X-answers
            # exist for too few subjects); dropped when it equals the Y-answer
            xw = {t: first_word(xmeta[A]["continuation"][xrow[t]]) for t in {r[3] for r in rows}}
            xans = [xw[t] if xw[t] != first_word(a) else "<none>" for (_, _, _, t, _, a) in rows]
            hit, hit_x, _ = run_patched(model, tok, prompts, pos, [r[4] for r in rows], lB, ans, cfg["batch_size"],
                                        extra_answers=xans)
            out = dict(layers=layers, lB=lB, lB_deep_self=lBd, n_donor_only=len(don), n_both=len(ref), acc={}, x_leak={})
            # split donor-only facts into half-known (dark) and truly unknown, by B's own candidate ranking
            sub = [("donor_only_dark" if dark.get(r[3], False) else "donor_only_unknown") if r[0] == "donor_only" else None
                   for r in rows]
            dup = [k for k, sb in enumerate(sub) if sb]  # donor-only rows are counted again under their sub-split
            tags = np.array([f"{r[0]}|{r[1]}" for r in rows] + [f"{sub[k]}|{rows[k][1]}" for k in dup])
            rows = rows + [rows[k] for k in dup]
            hit = np.concatenate([hit, hit[dup]])
            hit_x = np.concatenate([hit_x, np.zeros(len(dup), bool)])
            xans = xans + ["<none>"] * (len(rows) - len(xans))
            for tg in sorted(set(tags)):
                m = tags == tg
                g = [facts[r[2]]["subject"] for r, mm in zip(rows, m) if mm]
                setname, cond = tg.split("|")
                out["acc"].setdefault(setname, {})[cond] = bootstrap_mean_ci(hit[m].astype(float), g, n_boot=cfg["n_boot"])
                has_x = np.array([xa != "<none>" for xa in xans]) & m
                if setname == "both_recall" and has_x.any():
                    out["x_leak"][cond] = dict(n=int(has_x.sum()), outputs_donor_X_word=float(hit_x[has_x].mean()),
                                               outputs_Y_answer=float(hit[has_x].mean()))
            dump(out, path)
            results[key] = out
            a = out["acc"]
            log(f"[m1x] {key} L{layers} lB={lB} donor_only(n={len(don)}): "
                + " ".join(f"{c}={v['mean']:.3f}" for c, v in a["donor_only"].items())
                + f" | both(n={len(ref)}): " + " ".join(f"{c}={v['mean']:.3f}" for c, v in a["both_recall"].items())
                + f" ({time.time() - t0:.0f}s)")
        if model is not None:
            del model
    if args.pairs:
        return
    # summary over pairs
    summ = {}
    for setname in ("donor_only", "donor_only_dark", "donor_only_unknown", "both_recall"):
        conds = sorted({c for r in results.values() for c in r["acc"].get(setname, {})})
        summ[setname] = {c: float(np.median([r["acc"][setname][c]["mean"] for r in results.values() if c in r["acc"].get(setname, {})]))
                         for c in conds}
    br = [r["acc"]["both_recall"] for r in results.values()]
    for nm in ("mid", "deep", "chosen"):
        summ[f"cross_over_same_{nm}_median"] = float(np.median([b[f"cross_{nm}"]["mean"] / b[f"same_{nm}"]["mean"]
                                                                for b in br if b[f"same_{nm}"]["mean"] > 0]))
    summ["self_cross_over_self_same_median"] = float(np.median([b["self_cross"]["mean"] / b["self_same"]["mean"] for b in br]))
    dump(dict(pairs=results, summary=summ), os.path.join(run_dir, "results.json"))
    log(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
