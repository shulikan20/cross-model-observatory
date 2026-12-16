"""Phase 2: model stitching within the Qwen family (shared tokenizer -> exact token alignment). Investigative;
expectations FINDINGS 2026-12-13 ~05:4x. Question: is the digested operator state (H-020: does not transfer at the
rule tokens, 0.06) linearly mappable when MORE positions move together, or not at all?

Rule twins (clean / flipped rule, same query) as in p2_rule_transplant; val split. For recipient B and donor A, at relative
depth f (layer round(f*L), capped at L-1, both models), A's states are mapped by a ridge map with intercept
(fit on all token positions >= 1 of the corpus texts - bank sentences + rule texts of the OTHER rule family -
sink-filtered) and written into B's residual stream at a set of positions:
  full  : all positions >= 1, on the clean prompt and on the flipped prompt -> E_full = (s_c - s_f) / (Mc - Mf)
  rest  : flipped prompt; rule-text tokens identical in both prompts, after the first differing token
  after : rest + every position after the rule text (query + answer prefix)
  diff  : flipped prompt; the differing tokens only
  E_x = (M_x[src clean] - M_x[src flipped]) / (Mc - Mf): a contrast, like E_full, so damage common to both sources
  cancels (smoke test: a non-contrast version gave 1.0-1.5 under the permuted-map control). '_raw' keeps the
  non-contrast (M_x[src clean] - Mf) / (Mc - Mf) for reference.
Control: 'rand' = same, with a ridge map fit on row-permuted pairs (destroys the correspondence).
Self (A = B) uses the identity map: E_full = 1 by construction; rest/after/diff = within-model token-level patches.

    python3 -m experiments.p2_stitch --config configs/p2_stitch.yaml
"""
import argparse
import os
import time
from collections import defaultdict

import numpy as np
import torch
import yaml

from experiments.p2_rule_locus import answer_split, last_logprobs, pair_items, replace_states
from experiments.p2_rule_transplant import corpus_texts
from lab import models
from lab.data.rules import all_items
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def layer_for(L, f):
    return min(int(round(f * L)), L - 1)


@torch.no_grad()
def all_states(model, tok, id_lists, layers, bs=16):
    """Per sequence: {layer: [T, d] float32} (all positions)."""
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(id_lists), bs):
        chunk = id_lists[i: i + bs]
        T = max(map(len, chunk))
        ids = torch.full((len(chunk), T), tok.pad_token_id or 0, dtype=torch.long)
        mask = torch.zeros((len(chunk), T), dtype=torch.long)
        for k, e in enumerate(chunk):
            ids[k, :len(e)] = torch.tensor(e); mask[k, :len(e)] = 1
        hs = model.base_model(input_ids=ids.to(dev), attention_mask=mask.to(dev), output_hidden_states=True).hidden_states
        for k, e in enumerate(chunk):
            out.append({l: hs[l][k, :len(e)].float().cpu().numpy() for l in layers})
    return out


def fit_map(XA, XB, lam, perm=None):
    X, Y = XA.astype(np.float64), XB.astype(np.float64)
    if perm is not None:
        X = X[perm]
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    G = Xc.T @ Xc
    W = np.linalg.solve(G + lam * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), Xc.T @ Yc)
    return lambda Z: (Z.astype(np.float64) - mx) @ W + my


def build_pairs(cfg, tok):
    items = [i for i in all_items(cfg["seed"], cfg.get("contrast_items", False), cfg.get("footprint_items", False), cfg.get("edit_items", False), cfg.get("para_items", False), cfg.get("neg_items", False), cfg.get("fact_items", False), cfg.get("order_items", False), cfg.get("example_items", False))
             if i["split"] in cfg["splits"] and f"{i['family']}/{i['rule']}" in cfg["rules"]]
    pairs, k = [], defaultdict(int)
    for c, f in pair_items(items):
        key = f"{c['family']}/{c['rule']}"
        if k[key] >= cfg["max_pairs_per_rule"]:
            continue
        sp = answer_split(tok, c["answer"], f["answer"])
        if sp is None:
            continue
        pre, a_c, a_f = sp
        rc, rf = models.encode(tok, c["rule_text"]), models.encode(tok, f["rule_text"])
        ic = models.encode(tok, c["rule_text"] + c["query"]) + pre
        if_ = models.encode(tok, f["rule_text"] + f["query"]) + pre
        if len(ic) != len(if_) or len(rc) != len(rf) or ic[:len(rc)] != rc or if_[:len(rf)] != rf:
            continue  # need exact token alignment of the twins and a clean rule/query boundary
        dif = [t for t in range(len(ic)) if ic[t] != if_[t]]
        if not dif or max(dif) >= len(rc):
            continue
        nr = len(rc)
        rest = [t for t in range(dif[0] + 1, nr) if t not in dif]
        after = rest + list(range(nr, len(ic)))
        d = dict(key=key, ic=ic, if_=if_, a_c=a_c, a_f=a_f, rest=rest, after=after, diff=dif, fam=c["family"])
        d["item"] = c["rule_text"] + "||" + c["query"]  # 2026-12-13: identity for cross-tokenizer matching
        if cfg.get("split_rest"):  # 2026-12-13: bare-space tokens (Qwen writes ' 1' as ' ' + '1') vs the rest
            d["rest_sp"] = [t for t in rest if tok.decode([ic[t]]) == " "]
            d["rest_nosp"] = [t for t in rest if tok.decode([ic[t]]) != " "]
        pairs.append(d)
        k[key] += 1
    return pairs


def arith_texts(seed=0, n=300):
    """Generic arithmetic text for the map fit (added 2026-12-13 after S4 failed): true sums/products written with
    real operators and with OTHER invented symbols (@ $ ^ ~, never # & %), in the same 'So a ? b =' query frame.
    Carries no tested rule and no rule offset; family None, so it is never held out."""
    rng = np.random.default_rng(seed + 99)
    out = []
    for i in range(n):
        a, b = int(rng.integers(1, 10)), int(rng.integers(1, 10))
        kind = i % 4
        if kind == 0:
            t = f"We know that {a} + {b} = {a + b}. So {a} + {b} = {a + b}"
        elif kind == 1:
            t = f"In ordinary arithmetic, {a} times {b} is {a * b}. So {a} * {b} = {a * b}"
        else:
            sym = "@$^~"[int(rng.integers(0, 4))]
            t = f"In Omega notation, a {sym} b means a + b. So {a} {sym} {b} = {a + b}"
        out.append((t, None))
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_stitch.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    ms = cfg["models"]
    # the Qwen family shares one tokenizer: build pairs once, check identity across models
    S, pairs, corpus_ids, corpus_fam, Ls = {}, None, None, None, {}
    for m in ms:
        t0 = time.time()
        model, tok = models.load(m)
        L = models.n_layers(model); Ls[m] = L
        if pairs is None:
            pairs = build_pairs(cfg, tok)
            ct = corpus_texts() + (arith_texts(cfg["seed"]) if cfg.get("extra_corpus") in ("arith", "arith+prompts") else [])
            if cfg.get("extra_corpus") == "arith+prompts":  # 2026-12-13: same-format fit text = train-split prompts
                # (rule + query) of every rule, tagged with their rule key so the rule holdout removes the tested rule
                seen = set()
                for i in all_items(cfg["seed"]):
                    t = i["rule_text"] + i["query"]
                    if i["split"] == "train" and t not in seen:
                        seen.add(t); ct.append((t, f"{i['family']}/{i['rule']}"))
            corpus_ids = [models.encode(tok, t) for t, _ in ct]; corpus_fam = [f for _, f in ct]
            ref_tok = tok
            log(f"[stitch] {len(pairs)} pairs: {dict((k, sum(p['key'] == k for p in pairs)) for k in cfg['rules'])}")
        else:
            assert tok("Everything that 7 # 3 means")["input_ids"] == ref_tok("Everything that 7 # 3 means")["input_ids"]
        layers = sorted({layer_for(L, f) for f in cfg["fracs"]})
        S[m] = dict(corpus=all_states(model, tok, corpus_ids, layers),
                    clean=all_states(model, tok, [p["ic"] for p in pairs], layers),
                    flip=all_states(model, tok, [p["if_"] for p in pairs], layers))
        del model
        log(f"[stitch] states {m} {time.time() - t0:.0f}s")
    rng = np.random.default_rng(cfg["seed"])
    fam_of = lambda f: None if f is None else f.split("/")[0]
    for B in cfg.get("recipients", ms):  # 2026-12-16 (D-047): random-init donors are never recipients
        path = os.path.join(run, f"B_{B}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(B); dev = next(model.parameters()).device
        maps = {}
        for A in ms:
            for f in cfg["fracs"]:
                la, lb = layer_for(Ls[A], f), layer_for(Ls[B], f)
                hold = cfg.get("holdout", "family")  # family: drop the whole rule family; rule: drop only the tested rule
                for fam in sorted({p["fam" if hold == "family" else "key"] for p in pairs}):
                    keep = [i for i, cf in enumerate(corpus_fam) if (fam_of(cf) if hold == "family" else cf) != fam]
                    XA = np.concatenate([S[A]["corpus"][i][la][1:] for i in keep])
                    XB = np.concatenate([S[B]["corpus"][i][lb][1:] for i in keep])
                    na, nb = np.linalg.norm(XA, axis=1), np.linalg.norm(XB, axis=1)
                    ok = (na < 5 * np.median(na)) & (nb < 5 * np.median(nb))
                    XA, XB = XA[ok], XB[ok]
                    if A == B:
                        maps[(A, f, fam)] = {"map": lambda Z: Z.astype(np.float64)}
                    else:
                        maps[(A, f, fam)] = {"map": fit_map(XA, XB, cfg["ridge"])}
                    maps[(A, f, fam)]["rand"] = fit_map(XA, XB, cfg["ridge"], perm=rng.permutation(len(XA)))
                if hold == "rule" and A != B:  # family-holdout maps too, for the fidelity comparison only
                    for fam in sorted({p["fam"] for p in pairs}):
                        keep = [i for i, cf in enumerate(corpus_fam) if fam_of(cf) != fam]
                        XA = np.concatenate([S[A]["corpus"][i][la][1:] for i in keep])
                        XB = np.concatenate([S[B]["corpus"][i][lb][1:] for i in keep])
                        na, nb = np.linalg.norm(XA, axis=1), np.linalg.norm(XB, axis=1)
                        ok = (na < 5 * np.median(na)) & (nb < 5 * np.median(nb))
                        maps[(A, f, "FAM:" + fam)] = {"map": fit_map(XA[ok], XB[ok], cfg["ridge"])}

        def margin(ids, layer=None, pos=None, vecs=None, pr=None):
            x = torch.tensor([ids], device=dev)
            if layer is None:
                lp = last_logprobs(model, x)[0]
            else:
                T = len(ids); mask = torch.zeros(1, T, dtype=torch.bool); mask[0, pos] = True
                new = torch.zeros(1, T, vecs.shape[1]); new[0, pos] = torch.tensor(vecs[pos], dtype=torch.float32)
                with replace_states(model, layer, mask.to(dev), new.to(dev)):
                    lp = last_logprobs(model, x)[0]
            return float(lp[pr[0]] - lp[pr[1]])
        rows = []
        for k, p in enumerate(pairs):
            pr = (p["a_c"], p["a_f"])
            Mc, Mf = margin(p["ic"], pr=pr), margin(p["if_"], pr=pr)
            row = dict(key=p["key"], Mc=Mc, Mf=Mf, cells={})
            if Mc - Mf < cfg["min_gap"]:
                row["used"] = False; rows.append(row); continue
            row["used"] = True
            T = len(p["ic"]); allpos = list(range(1, T))
            for A in ms:
                for f in cfg["fracs"]:
                    la, lb = layer_for(Ls[A], f), layer_for(Ls[B], f)
                    c = {}
                    for mk in ("map", "rand"):
                        M = maps[(A, f, p["fam" if cfg.get("holdout", "family") == "family" else "key"])][mk]
                        if A == B and mk == "map":
                            vc, vf = S[A]["clean"][k][la], S[A]["flip"][k][la]
                        else:
                            vc, vf = M(S[A]["clean"][k][la]), M(S[A]["flip"][k][la])
                        sc = margin(p["ic"], lb, allpos, vc, pr); sf = margin(p["if_"], lb, allpos, vf, pr)
                        c[f"{mk}_full"] = (sc - sf) / (Mc - Mf)
                        c[f"{mk}_full_c"] = (sc - Mf) / (Mc - Mf)
                        for g in ("rest", "after", "diff", "rest_sp", "rest_nosp"):
                            if p.get(g):  # contrast: same positions, source clean vs source flipped (cancels damage)
                                mc_ = margin(p["if_"], lb, p[g], vc, pr); mf_ = margin(p["if_"], lb, p[g], vf, pr)
                                c[f"{mk}_{g}"] = (mc_ - mf_) / (Mc - Mf)
                                c[f"{mk}_{g}_raw"] = (mc_ - Mf) / (Mc - Mf)
                                if cfg.get("resist") and g == "rest" and mk == "map" and A != B:
                                    # 2026-12-13 resistance diagnosis: mapped donor difference vs B's own difference
                                    P = p[g]
                                    dA = (vc - vf)[P]; dB = (S[B]["clean"][k][lb] - S[B]["flip"][k][lb]).astype(np.float64)[P]
                                    na, nb = np.linalg.norm(dA, axis=1), np.linalg.norm(dB, axis=1)
                                    c["res_norm_ratio"] = float(np.median(na / (nb + 1e-12)))
                                    c["res_cos"] = float(np.median((dA * dB).sum(1) / (na * nb + 1e-12)))
                                    base = S[B]["flip"][k][lb].astype(np.float64)
                                    for a_ in cfg["resist"]:  # additive dose
                                        vb = base.copy(); vb[P] += a_ * dA
                                        c[f"res_add{a_:g}"] = (margin(p["if_"], lb, P, vb, pr) - Mf) / (Mc - Mf)
                                    vb = base.copy(); vb[P] += dA * (nb / (na + 1e-12))[:, None]  # norm-matched per position
                                    c["res_addnorm"] = (margin(p["if_"], lb, P, vb, pr) - Mf) / (Mc - Mf)
                                    vb = base.copy(); vb[P] += dB
                                    c["res_addown"] = (margin(p["if_"], lb, P, vb, pr) - Mf) / (Mc - Mf)
                                if cfg.get("additive") and g in ("rest", "rest_sp", "rest_nosp"):
                                    # additive (transplant-style): B's own flipped state + mapped donor difference
                                    vb = S[B]["flip"][k][lb].astype(np.float64) + (vc - vf)
                                    ma_ = margin(p["if_"], lb, p[g], vb, pr)
                                    c[f"{mk}_{g}_add"] = (ma_ - Mf) / (Mc - Mf)
                    if A != B:  # map fidelity on this prompt: cosine(mapped A state, B's own state), positions >= 1
                        Mv, Bv = maps[(A, f, p["fam" if cfg.get("holdout", "family") == "family" else "key"])]["map"](S[A]["clean"][k][la][1:]), S[B]["clean"][k][lb][1:].astype(np.float64)
                        cs = (Mv * Bv).sum(1) / (np.linalg.norm(Mv, axis=1) * np.linalg.norm(Bv, axis=1) + 1e-12)
                        c["fid_cos"] = float(np.median(cs))
                        c["fid_r2"] = float(1 - ((Mv - Bv) ** 2).sum() / ((Bv - Bv.mean(0)) ** 2).sum())
                        if (A, f, "FAM:" + p["fam"]) in maps:
                            Mv = maps[(A, f, "FAM:" + p["fam"])]["map"](S[A]["clean"][k][la][1:])
                            cs = (Mv * Bv).sum(1) / (np.linalg.norm(Mv, axis=1) * np.linalg.norm(Bv, axis=1) + 1e-12)
                            c["fid_cos_fam"] = float(np.median(cs))
                    row["cells"][f"{A}|{f}"] = c
            rows.append(row)
            if k % 20 == 0:
                log(f"[stitch] B={B} {k}/{len(pairs)}")
        dump(dict(B=B, fracs=cfg["fracs"], rows=rows), path)
        log(f"[stitch] B={B} done {time.time() - t0:.0f}s")
        del model
    log("[stitch] done")


if __name__ == "__main__":
    main()
