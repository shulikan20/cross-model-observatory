"""Phase 2, Block B: competition between conflicting rule states (Qwen family, shared tokenizer). Exploratory.

Recipient B reads the CLEAN rule. At depth f, on the rule positions R = diff + rest (tokens from the first difference
to the end of the rule), we inject the CONFLICTING (flipped) rule state from donor A (A == B: B's own flipped state;
A != B: A's flipped state mapped linearly into B, H-029 maps = rule-holdout + arithmetic corpus for operator rules).

Effect E = (M - Mf) / (Mc - Mf): 1 = B keeps its own rule, 0 = B switched to the injected rule.
  rep_diff / rep_rest_q{q} / rep_all: replace the differing tokens / a nested random fraction q of the rest /
            all of R with M(A_f)                                                  (which territory decides)
  add_a{a}: B_c + a * (M(A_f) - M(A_c)) on all of R                               (how strong a push is needed)
  rnd_a{a}: B_c + a * random direction with the same per-position norm          (damage control for add)
  cos:      median cos(M(A_f) - M(A_c), B_f - B_c) over R                          (alignment with B's own coding)
  ratio:    median norm ratio of the same two differences
  *_dm:     drop in log(p(a_c) + p(a_f)) vs the clean run (nats): > 1 marks damage, not a switch

    python3 -m experiments.p2_compete --config configs/p2_compete.yaml
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import yaml

from experiments.p2_rule_locus import last_logprobs, replace_states
from experiments.p2_rule_transplant import corpus_texts
from experiments.p2_stitch import all_states, arith_texts, build_pairs, fit_map, layer_for
from lab import models
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_compete.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    ms = cfg["models"]
    S, pairs, corpus_fam, Ls = {}, None, None, {}
    for m in ms:
        t0 = time.time()
        model, tok = models.load(m)
        L = models.n_layers(model); Ls[m] = L
        if pairs is None:
            pairs = build_pairs(cfg, tok)
            ct = corpus_texts() + arith_texts(cfg["seed"])
            corpus_ids = [models.encode(tok, t) for t, _ in ct]; corpus_fam = [f for _, f in ct]
            log(f"[compete] {len(pairs)} pairs")
        layers = sorted({layer_for(L, f) for f in cfg["fracs"]})
        S[m] = dict(corpus=all_states(model, tok, corpus_ids, layers),
                    clean=all_states(model, tok, [p["ic"] for p in pairs], layers),
                    flip=all_states(model, tok, [p["if_"] for p in pairs], layers))
        del model
        log(f"[compete] states {m} {time.time() - t0:.0f}s")
    rng = np.random.default_rng(cfg["seed"])
    for B in cfg.get("recipients", ms):
        path = os.path.join(run, f"B_{B}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(B); dev = next(model.parameters()).device
        maps = {}
        for A in ms:
            if A == B:
                continue
            for f in cfg["fracs"]:
                la, lb = layer_for(Ls[A], f), layer_for(Ls[B], f)
                for key in sorted({p["key"] for p in pairs}):  # rule holdout
                    keep = [i for i, cf in enumerate(corpus_fam) if cf != key]
                    XA = np.concatenate([S[A]["corpus"][i][la][1:] for i in keep])
                    XB = np.concatenate([S[B]["corpus"][i][lb][1:] for i in keep])
                    na, nb = np.linalg.norm(XA, axis=1), np.linalg.norm(XB, axis=1)
                    ok = (na < 5 * np.median(na)) & (nb < 5 * np.median(nb))
                    maps[(A, f, key)] = fit_map(XA[ok], XB[ok], cfg["ridge"])

        def margin(ids, layer, pos, vecs, pr):
            x = torch.tensor([ids], device=dev)
            if layer is None:
                lp = last_logprobs(model, x)[0]
            else:
                T = len(ids); mask = torch.zeros(1, T, dtype=torch.bool); mask[0, pos] = True
                new = torch.zeros(1, T, vecs.shape[1]); new[0, pos] = torch.tensor(vecs[pos], dtype=torch.float32)
                with replace_states(model, layer, mask.to(dev), new.to(dev)):
                    lp = last_logprobs(model, x)[0]
            return float(lp[pr[0]] - lp[pr[1]]), float(torch.logsumexp(lp[list(pr)], 0))
        rows = []
        for k, p in enumerate(pairs):
            pr = (p["a_c"], p["a_f"])
            (Mc, massc), (Mf, _) = margin(p["ic"], None, None, None, pr), margin(p["if_"], None, None, None, pr)
            row = dict(key=p["key"], Mc=Mc, Mf=Mf, cells={})
            if Mc - Mf < cfg["min_gap"]:
                row["used"] = False; rows.append(row); continue
            row["used"] = True
            R = sorted(p["diff"] + p["rest"])
            order = list(rng.permutation(p["rest"]))  # nested random subsets of the rest positions

            def rec(c, name, out):  # E and answer-mass drop (nats; > 1 = damage, not a switch)
                c[name] = (out[0] - Mf) / (Mc - Mf); c[name + "_dm"] = massc - out[1]
            for A in ms:
                for f in cfg["fracs"]:
                    la, lb = layer_for(Ls[A], f), layer_for(Ls[B], f)
                    if A == B:
                        mAc, mAf = S[A]["clean"][k][la].astype(np.float64), S[A]["flip"][k][la].astype(np.float64)
                    else:
                        M = maps[(A, f, p["key"])]
                        mAc, mAf = M(S[A]["clean"][k][la]), M(S[A]["flip"][k][la])
                    Bc, Bf = S[B]["clean"][k][lb].astype(np.float64), S[B]["flip"][k][lb].astype(np.float64)
                    dA, dB = (mAf - mAc)[R], (Bf - Bc)[R]
                    na, nb = np.linalg.norm(dA, axis=1), np.linalg.norm(dB, axis=1)
                    c = dict(cos=float(np.median((dA * dB).sum(1) / (na * nb + 1e-12))), ratio=float(np.median(na / (nb + 1e-12))))
                    if cfg.get("v2"):  # D-026: separate strength / compatibility / interference / opposition
                        v = Bc.copy(); v[R] = mAf[R]; rec(c, "rep_conf", margin(p["ic"], lb, R, v, pr))
                        v = Bc.copy(); v[R] = mAc[R]; rec(c, "rep_comp", margin(p["ic"], lb, R, v, pr))
                        v = Bc.copy(); v[R] += (mAf - mAc)[R]; rec(c, "add_conf", margin(p["ic"], lb, R, v, pr))
                        coef = (dA * dB).sum(1) / (nb ** 2 + 1e-12)  # per-position projection of dA onto B's own dB
                        v = Bc.copy(); v[R] += coef[:, None] * dB; rec(c, "add_proj", margin(p["ic"], lb, R, v, pr))
                        v = Bc.copy(); v[R] += dA - coef[:, None] * dB; rec(c, "add_orth", margin(p["ic"], lb, R, v, pr))
                        u = rng.standard_normal(dA.shape); u *= (na / np.linalg.norm(u, axis=1))[:, None]
                        v = Bc.copy(); v[R] += u; rec(c, "rnd_a1", margin(p["ic"], lb, R, v, pr))
                        c["coef"] = float(np.median(coef))
                        if cfg.get("v3"):  # dose / subspace follow-up (FINDINGS 2026-12-13, competition v3)
                            v = Bc.copy(); v[R] += dB * (na / (nb + 1e-12))[:, None]; rec(c, "add_ownN", margin(p["ic"], lb, R, v, pr))
                            for kx in (2, 4):
                                v = Bc.copy(); v[R] += kx * coef[:, None] * dB; rec(c, f"add_proj_x{kx}", margin(p["ic"], lb, R, v, pr))
                            v = Bc.copy(); v[R] += 0.5 * dA; rec(c, "add_conf_h", margin(p["ic"], lb, R, v, pr))
                            v = Bc.copy(); v[R] += 2 * (dA - coef[:, None] * dB); rec(c, "add_orth_x2", margin(p["ic"], lb, R, v, pr))
                        row["cells"][f"{A}|{f}"] = c
                        continue
                    v = Bc.copy(); v[p["diff"]] = mAf[p["diff"]]
                    rec(c, "rep_diff", margin(p["ic"], lb, p["diff"], v, pr))
                    for q in cfg["qs"]:
                        P = sorted(order[:max(1, int(round(q * len(order))))])
                        v = Bc.copy(); v[P] = mAf[P]
                        rec(c, f"rep_rest_q{q:g}", margin(p["ic"], lb, P, v, pr))
                    v = Bc.copy(); v[R] = mAf[R]
                    rec(c, "rep_all", margin(p["ic"], lb, R, v, pr))
                    for a_ in cfg["alphas"]:
                        v = Bc.copy(); v[R] += a_ * (mAf - mAc)[R]
                        rec(c, f"add_a{a_:g}", margin(p["ic"], lb, R, v, pr))
                    for a_ in cfg["rand_alphas"]:
                        u = rng.standard_normal(dA.shape); u *= (na / np.linalg.norm(u, axis=1))[:, None]
                        v = Bc.copy(); v[R] += a_ * u
                        rec(c, f"rnd_a{a_:g}", margin(p["ic"], lb, R, v, pr))
                    row["cells"][f"{A}|{f}"] = c
            rows.append(row)
            if k % 10 == 0:
                log(f"[compete] B={B} {k}/{len(pairs)}")
        dump(dict(B=B, rows=rows), path)
        log(f"[compete] B={B} done {time.time() - t0:.0f}s")
        del model
    log("[compete] done")


if __name__ == "__main__":
    main()
