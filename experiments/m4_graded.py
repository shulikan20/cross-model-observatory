"""M4 (Block M, H-044): does a latent channel beat words for GRADED content? FINDINGS 2026-12-14 M4 expectations.

Task: a coin-flip record (n_flips results, heads-rate p ~ U(0.1, 0.9)); the graded content is the observed
heads frequency q. Readout R = logp(" heads") - logp(" tails") after the shared suffix SUF. Metric per channel:
Pearson r(R, q) over test sequences, and r restricted to q >= 0.6 (resolution inside "mostly heads").
Sender A = qwen1.5b. Receivers B: smollm1.7b, olmo1b (cross-family) and qwen1.5b (self).
Channels into B:
  full      B reads the record itself (ceiling for any channel)
  summary   A's own one-sentence greedy summary of the record, relayed: "A colleague looked at some coin flips
            and said: <summary>" + SUF
  counts    a structured record with exact counts ("heads: 13, tails: 7") + SUF (words that carry numbers)
  none      neutral prompt "Some coin flips were made." + SUF (floor)
  latent    neutral prompt; B's states at the SUF positions (aligned from the end) at layer round(f*L_B) replaced
            by a ridge map of A's SUF states at round(f*L_A) on the full record; map fit on TRAIN records
            (A full-record SUF states -> B full-record SUF states)
  self      neutral prompt with B's OWN full-record SUF states patched in (ceiling of the patch site)
  shuffled  latent with A's state from a different test record (content control)
  rand      neutral SUF states + random directions with the latent delta's per-position norms

    python3 -m experiments.m4_graded --config configs/m4_graded.yaml
"""
import argparse
import contextlib
import os
import time

import numpy as np
import torch
import yaml

from experiments.m1_forms import free_cache
from experiments.p2_rule_locus import last_logprobs, replace_states
from experiments.p2_stitch import all_states, fit_map, layer_for
from lab import models
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SUF = "\nQuestion: what will the next flip be?\nAnswer: The next flip will be"
NEUTRAL = "Some coin flips were made."
# 2026-12-14 (M4 v2, after v1's insensitive readout): ask for a count out of 100; expected value over candidates
SUF_PCT = "\nQuestion: out of 100 more flips of this coin, about how many will land heads?\nAnswer: About"
CANDS = [10, 20, 30, 40, 50, 60, 70, 80, 90]


def records(seed, n, n_flips):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        p = rng.uniform(0.1, 0.9)
        f = ["heads" if x else "tails" for x in rng.random(n_flips) < p]
        out.append(dict(p=float(p), q=f.count("heads") / n_flips, flips=f))
    return out


def full_text(r):
    return "Coin flip results: " + ", ".join(r["flips"]) + "."


def counts_text(r):
    h = r["flips"].count("heads")
    return f"Coin flip counts: heads {h}, tails {len(r['flips']) - h}."


@torch.no_grad()
def summarise(model, tok, recs, max_new):
    dev = next(model.parameters()).device
    out = []
    for r in recs:
        ids = torch.tensor([models.encode(tok, full_text(r) + "\nIn one sentence, these results show that")], device=dev)
        g = model.generate(ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        s = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).split("\n")[0].strip()
        out.append("these results show that " + s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/m4_graded.yaml")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    global SUF
    pct = cfg.get("readout") == "percent"
    if pct:
        SUF = SUF_PCT
    if a.smoke:
        cfg = dict(cfg, name=cfg["name"] + "-smoke", n_train=40, n_test=12, receivers=["smollm1.7b"])
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    tr = records(cfg["seed"], cfg["n_train"], cfg["n_flips"])
    te = records(cfg["seed"] + 1, cfg["n_test"], cfg["n_flips"])
    t0 = time.time()
    # ---- sender
    A = cfg["sender"]
    model, tok = models.load(A); LA = models.n_layers(model)
    la = {f: layer_for(LA, f) for f in cfg["fracs"]}
    nsufA = len(models.encode(tok, SUF))
    sA = lambda recs: [{l: s[l][-nsufA:] for l in s} for s in
                       all_states(model, tok, [models.encode(tok, full_text(r) + SUF) for r in recs], sorted(set(la.values())))]
    SA_tr, SA_te = sA(tr), sA(te)
    summ = summarise(model, tok, te, cfg["max_summary_tokens"])
    log(f"[m4] sender {A} states + {len(summ)} summaries ({time.time() - t0:.0f}s); e.g. {summ[0]!r}")
    del model; free_cache()
    rng = np.random.default_rng(cfg["seed"])
    res = dict(sender=A, q=[r["q"] for r in te], summaries=summ, receivers={})
    for B in cfg["receivers"]:
        t1 = time.time()
        model, tok = models.load(B); LB = models.n_layers(model); dev = next(model.parameters()).device
        h_id = tok(" heads", add_special_tokens=False)["input_ids"][0]
        t_id = tok(" tails", add_special_tokens=False)["input_ids"][0]
        lb = {f: layer_for(LB, f) for f in cfg["fracs"]}
        nsuf = len(models.encode(tok, SUF))

        W = None
        if pct:
            from experiments.p2_rule_locus import w32
            W = w32(model)
            cand_ids = [tok(f" {c}", add_special_tokens=False)["input_ids"] for c in CANDS]

        def readout(text, layer=None, vecs=None):
            ids = models.encode(tok, text + SUF)
            if pct:  # expected count over candidates, scored by full-continuation log-likelihood (one batch)
                T0 = len(ids); Tm = T0 + max(map(len, cand_ids))
                x = torch.full((len(CANDS), Tm), tok.pad_token_id or 0, dtype=torch.long)
                for j, c in enumerate(cand_ids):
                    x[j, :T0 + len(c)] = torch.tensor(ids + c)
                ctx = contextlib.nullcontext()
                if layer is not None:
                    k = vecs.shape[0]
                    mask = torch.zeros(len(CANDS), Tm, dtype=torch.bool); mask[:, T0 - k:T0] = True
                    new = torch.zeros(len(CANDS), Tm, vecs.shape[1]); new[:, T0 - k:T0] = torch.tensor(vecs, dtype=torch.float32)
                    ctx = replace_states(model, layer, mask.to(dev), new.to(dev))
                with ctx:
                    h = model.base_model(input_ids=x.to(dev)).last_hidden_state.float()
                lp = torch.log_softmax(h @ W.T, -1)
                sc = []
                for j, c in enumerate(cand_ids):
                    sc.append(sum(float(lp[j, T0 - 1 + t, c[t]]) for t in range(len(c))))
                sc = np.array(sc); w = np.exp(sc - sc.max()); w /= w.sum()
                return float(w @ np.array(CANDS))
            x = torch.tensor([ids], device=dev)
            if layer is None:
                lp = last_logprobs(model, x)[0]
            else:
                T = len(ids); k = vecs.shape[0]
                mask = torch.zeros(1, T, dtype=torch.bool); mask[0, T - k:] = True
                new = torch.zeros(1, T, vecs.shape[1]); new[0, T - k:] = torch.tensor(vecs, dtype=torch.float32)
                with replace_states(model, layer, mask.to(dev), new.to(dev)):
                    lp = last_logprobs(model, x)[0]
            return float(lp[h_id] - lp[t_id])
        sB = lambda recs: [{l: s[l][-nsuf:] for l in s} for s in
                           all_states(model, tok, [models.encode(tok, full_text(r) + SUF) for r in recs], sorted(set(lb.values())))]
        SB_tr, SB_te = sB(tr), sB(te)
        neu = all_states(model, tok, [models.encode(tok, NEUTRAL + SUF)], sorted(set(lb.values())))[0]
        k = min(nsuf, nsufA)
        if cfg.get("precheck_only"):  # v2 sensitivity check: full channel only
            res["receivers"][B] = {"full": [readout(full_text(r)) for r in te]}
            log(f"[m4] receiver {B} precheck done ({time.time() - t1:.0f}s)")
            del model; free_cache(); continue
        R = {"full": [readout(full_text(r)) for r in te],
             "summary": [readout("A colleague looked at some coin flips and said: " + s[0].upper() + s[1:] + ".") for s in summ],
             "counts": [readout(counts_text(r)) for r in te],
             "none": [readout(NEUTRAL)] * len(te)}
        perm = rng.permutation(len(te))
        for f in cfg["fracs"]:
            l_a, l_b = la[f], lb[f]
            M = fit_map(np.concatenate([s[l_a][-k:] for s in SA_tr]), np.concatenate([s[l_b][-k:] for s in SB_tr]), cfg["ridge"])
            lat, slf, shf, rnd = [], [], [], []
            base = neu[l_b][-k:].astype(np.float64)
            for i in range(len(te)):
                v = M(SA_te[i][l_a][-k:])
                lat.append(readout(NEUTRAL, l_b, v))
                slf.append(readout(NEUTRAL, l_b, SB_te[i][l_b][-k:].astype(np.float64)))
                shf.append(readout(NEUTRAL, l_b, M(SA_te[perm[i]][l_a][-k:])))
                d = v - base
                u = rng.standard_normal(d.shape); u = u / np.linalg.norm(u, axis=1, keepdims=True) * np.linalg.norm(d, axis=1, keepdims=True)
                rnd.append(readout(NEUTRAL, l_b, base + u))
            R[f"latent|{f}"], R[f"self|{f}"], R[f"shuffled|{f}"], R[f"rand|{f}"] = lat, slf, shf, rnd
            # map fit quality on test (R^2 over positions), for the diagnosis
            Yp = np.concatenate([M(SA_te[i][l_a][-k:]) for i in range(len(te))])
            Yt = np.concatenate([SB_te[i][l_b][-k:] for i in range(len(te))]).astype(np.float64)
            R[f"map_r2|{f}"] = float(1 - ((Yp - Yt) ** 2).sum() / ((Yt - Yt.mean(0)) ** 2).sum())
        res["receivers"][B] = R
        log(f"[m4] receiver {B} done ({time.time() - t1:.0f}s)")
        del model; free_cache()
    q = np.array(res["q"]); hi = q >= 0.6
    for B, R in res["receivers"].items():
        for ch, v in R.items():
            if isinstance(v, list):
                v = np.array(v)
                r_all = float(np.corrcoef(v, q)[0, 1]) if v.std() > 0 else 0.0
                r_hi = float(np.corrcoef(v[hi], q[hi])[0, 1]) if v[hi].std() > 0 else 0.0
                log(f"[m4] {B} {ch:14s} r {r_all:.3f}  r(q>=0.6) {r_hi:.3f}")
    dump(res, os.path.join(run, "result.json"))
    log("[m4] done")


if __name__ == "__main__":
    main()
