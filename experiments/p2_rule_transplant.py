"""Step 3b: rule transplantation. Can a rule learned in context by model A be installed in model B?

Setting: twin prompts (CLEAN rule / FLIPPED rule, same query). Recipient B runs FLIPPED; we add to B's
states at layer lB, at word-aligned rule positions, the donor's clean-minus-flipped difference mapped
into B's space:   h_B <- h_B + alpha * M_{A->B}(h_A_clean - h_A_flip)
Effect E = (M_patched - M_flip) / (M_clean - M_flip) on B's margin (1 = as if B had read the clean rule).

Positions are word-aligned across tokenisers: the last token of each word (regex \\w+).
  diffw: words that differ between twins (labels / sign) - carries the label identity itself
  restw: words after the first difference up to the rule's end (they can only know the assignment by
         having read it) - the 'binding' positions
Because all rule positions precede the query, the transplanted difference cannot contain the query
entity: any effect on held-out entities is RULE transfer by construction. (FACT transfer - the
LAST-position difference for the same vs a different entity - is not in this version.)

Map M_{A->B}: ridge regression (no intercept on differences) fit on word-final token states of a
fitting corpus: stimulus-bank sentences + rule texts of the OTHER rule families (leave-one-family-out),
so the test rule's sentences are never used to fit the map. A==B gives the within-model reference.

Controls: sham (alpha=0); mapped difference randomly rotated per position (same norm); norm-matched
isotropic noise; map fit on shuffled rows; dose alpha in cfg['alphas'].
Behavioural comparators for B: rule as text (CLEAN prompt, E=1 by definition) and as structured data
(a lexicon table instead of a sentence).

    python3 -m experiments.p2_rule_transplant --config configs/p2_rule_transplant.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import defaultdict

import numpy as np
import torch
import yaml

from experiments.p2_rule_locus import answer_split, last_logprobs, pair_items, replace_states, w32
from lab import models
from lab.data.rules import PROPERTIES, all_items
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORD = re.compile(r"\w+|[^\w\s]")  # words and single punctuation marks (the operator sign is "+"/"-")


def word_final_tokens(tok, text):
    """[(word_index, char_end, token_index)] for every \\w+ word: index of the token holding its last char."""
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    offs = enc["offset_mapping"]
    out = []
    for wi, m in enumerate(WORD.finditer(text)):
        last = m.end() - 1
        for ti, (a, b) in enumerate(offs):
            if a <= last < b:
                out.append((wi, ti))
                break
    assert enc["input_ids"] == models.encode(tok, text)[-len(enc["input_ids"]):], "special tokens differ"
    return dict(out), len(enc["input_ids"])


def structured_rule(it):
    """Same information as the rule sentence, as a lexicon table (behavioural comparator)."""
    if not it["family"].startswith("classify"):
        return None
    p = {r[0]: r for r in PROPERTIES}[it["rule"]]
    m = re.search(r"called a (\w+), and every .* called a (\w+)\.", it["rule_text"])
    la, lb = m.group(1), m.group(2)
    return f"Vel lexicon\n{p[1]} that {p[2]}: {la}\n{p[1]} that {p[3]}: {lb}\n"


def corpus_texts():
    """(text, family or None). Bank sentences + every rule text; fits exclude the test rule's family."""
    bank = [json.loads(l)["text"] for l in open(os.path.join(ROOT, "data", "stimuli", "bank_v1.jsonl"))]
    bank = [(t, None) for t in bank if len(WORD.findall(t)) >= 3]
    rules = sorted(set((i["rule_text"], f"{i['family']}/{i['rule']}") for i in all_items()))
    return bank + rules


def layers_for(L, fracs):
    return [min(int(round(f * L)), L - 1) for f in fracs]  # one entry per frac (no dedup): index = depth


@torch.no_grad()
def states_at(model, tok, texts, layers, bs=32, emb_only=False):
    """Word-final states per text at the given layers: list of {layer: [n_words, d] float64}, word idx list.
    emb_only (2026-12-16, E2 / D-049): every requested layer returns the input embedding (hidden_states[0]),
    i.e. token identity at that position with no context mixing."""
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(texts), bs):
        chunk = texts[i: i + bs]
        enc = [models.encode(tok, t) for t in chunk]
        T = max(map(len, enc))
        ids = torch.full((len(chunk), T), tok.pad_token_id or 0, dtype=torch.long)
        mask = torch.zeros((len(chunk), T), dtype=torch.long)
        for k, e in enumerate(enc):  # right padding: positions are unaffected for causal models
            ids[k, :len(e)] = torch.tensor(e)
            mask[k, :len(e)] = 1
        hs = model.base_model(input_ids=ids.to(dev), attention_mask=mask.to(dev), output_hidden_states=True).hidden_states
        for k, t in enumerate(chunk):
            wf, n = word_final_tokens(tok, t)
            off = len(enc[k]) - n
            widx = sorted(wf)
            assert widx == list(range(len(WORD.findall(t)))), f"word without token: {t!r}"
            pos = [wf[w] + off for w in widx]
            out.append(({l: hs[0 if emb_only else l][k, pos].float().cpu().numpy() for l in layers}, widx))
    return out


def ridge(X, Y, lam):
    """W minimising ||XW - Y||^2 + lam*||W||^2 on centred data; lam scaled by mean eigenvalue."""
    X, Y = X.astype(np.float64), Y.astype(np.float64)
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    G = Xc.T @ Xc
    W = np.linalg.solve(G + lam * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), Xc.T @ Yc)
    return W


def _half(st):
    """2026-12-16 (Mac memory): store corpus states as float16. The model runs in bf16, so every value is a bf16
    number, which float16 holds exactly unless |x| > 65504 (then that layer stays float32)."""
    out = {}
    for l, x in st.items():
        h = x.astype(np.float16)
        out[l] = h if np.isfinite(h).all() else x
    return out


@torch.no_grad()
def donor_pass(name, pairs, cfg, log):
    """For model A: per family, corpus word states (fit side) and per-pair rule differences + last-pos diffs.
    'emb:<model>' (2026-12-16, E2 / D-049): token-identity donor = <model>'s input embedding at every layer."""
    emb = name.startswith("emb:")
    model, tok = models.load(name[4:] if emb else name)
    L = models.n_layers(model)
    layers = layers_for(L, cfg["layer_fracs"])
    ct = corpus_texts()
    if cfg.get("extra_corpus") == "arith":  # 2026-12-13 (H-029 follow-up): generic arithmetic text, family None
        from experiments.p2_stitch import arith_texts
        ct = ct + arith_texts(cfg["seed"])
    corpus = dict(states=[(_half(st), w) for st, w in states_at(model, tok, [t for t, _ in ct], sorted(set(layers)),
                                                                 emb_only=emb)],
                  fam=[f for _, f in ct])
    diffs, states = [], []
    for c, f in pairs:
        S = states_at(model, tok, [c["rule_text"] + c["query"], f["rule_text"] + f["query"]], sorted(set(layers)), bs=2,
                      emb_only=emb)
        (sc, wc), (sf, wf) = S
        assert wc == wf
        diffs.append({l: sc[l] - sf[l] for l in layers})
        if cfg.get("replace"):
            states.append({l: (sc[l], sf[l]) for l in layers})
    out = dict(model=name, L=L, layers=layers, corpus=corpus, diffs=diffs, states=states)
    del model
    return out


@torch.no_grad()
def run_recipient(name, donors, pairs, cfg, log, rng):
    model, tok = models.load(name)
    dev = next(model.parameters()).device
    L = models.n_layers(model)
    layers = layers_for(L, cfg["layer_fracs"])
    own = donors[name]["corpus"]
    maps, means = {}, {}

    def fit(dname, fam, la, lb):
        key = (dname, fam, la, lb)
        if key not in maps:
            D = donors[dname]["corpus"]
            keep = [i for i, fm in enumerate(D["fam"]) if fm != fam]
            # drop word 0 (position-0 attention-sink states) and sink outliers (> 5x median norm), D-012b/D-014
            XA = np.concatenate([D["states"][i][0][la][1:] for i in keep]).astype(np.float32)
            XB = np.concatenate([own["states"][i][0][lb][1:] for i in keep]).astype(np.float32)
            assert XA.shape[0] == XB.shape[0], (XA.shape, XB.shape)
            na, nb = np.linalg.norm(XA, axis=1), np.linalg.norm(XB, axis=1)
            ok = (na < 5 * np.median(na)) & (nb < 5 * np.median(nb))
            XA, XB = XA[ok], XB[ok]
            W = None if (dname == name and la == lb) else ridge(XA, XB, cfg["ridge"])
            maps[key] = (W, ridge(XA[rng.permutation(len(XA))], XB, cfg["ridge"]))
            means[key] = (XA.mean(0), XB.mean(0))
        return maps[key]
    results = []
    cur_fam, done_fams = None, set()
    for pi, (c, f) in enumerate(pairs):
        fam = f"{c['family']}/{c['rule']}"
        if fam != cur_fam:  # 2026-12-16 (H-085 OOM on the Mac): maps are per held-out rule; free the previous rule's
            assert fam not in done_fams, "pairs must be grouped by rule (map cache is cleared between rules)"
            if cur_fam is not None:
                done_fams.add(cur_fam)
            maps.clear(); means.clear(); cur_fam = fam
        pc, pf = c["rule_text"] + c["query"], f["rule_text"] + f["query"]
        sp = answer_split(tok, c["answer"], f["answer"])
        if sp is None:
            continue
        pre_ans, a_c, a_f = sp
        ic, if_ = models.encode(tok, pc) + pre_ans, models.encode(tok, pf) + pre_ans
        if len(ic) != len(if_):
            continue
        wf, n = word_final_tokens(tok, pf)
        off = len(models.encode(tok, pf)) - n
        words = WORD.findall(pf)
        wc_words = WORD.findall(pc)
        n_rule_words = len(WORD.findall(f["rule_text"]))
        dw = [i for i in range(len(words)) if words[i] != wc_words[i]]
        if not dw:
            continue
        groups = {"diffw": dw, "restw": [i for i in range(dw[0] + 1, n_rule_words) if i not in dw]}
        groups["both"] = sorted(groups["diffw"] + groups["restw"])
        ids = torch.tensor([ic, if_], device=dev)
        lp = last_logprobs(model, ids)
        Mc, Mf = float(lp[0, a_c] - lp[0, a_f]), float(lp[1, a_c] - lp[1, a_f])
        gap = Mc - Mf
        rec = dict(key=fam, entity=c["entity"], positive=c["positive"], gap=gap, M_clean=Mc, M_flip=Mf,
                   used=bool(gap >= cfg["min_gap"]), eff={})
        st = structured_rule(f)
        if st is not None:  # structured-data comparator: same information, lexicon format
            sc_ = structured_rule(c)
            q = f["query"].lstrip()
            lps = last_logprobs(model, torch.tensor([models.encode(tok, sc_ + q) + pre_ans], device=dev))
            rec["structured_E"] = (float(lps[0, a_c] - lps[0, a_f]) - Mf) / gap if gap else None
        if not rec["used"]:
            results.append(rec)
            continue
        T = len(if_)
        for dname, D in donors.items():
            k = pairs.index((c, f))
            dif_all = D["diffs"][k]
            for la, lb in zip(D["layers"], layers):  # same relative depth
                W, Wsh = fit(dname, fam, la, lb)
                rows, tags = [], []
                with torch.no_grad():
                    hs = model.base_model(input_ids=ids[1:], output_hidden_states=True).hidden_states[lb][0]
                hs64 = hs.float().cpu().numpy().astype(np.float64)
                for g, widx in groups.items():
                    dA = dif_all[la][widx]
                    dB = dA @ W if W is not None else dA
                    dBs = dA @ Wsh
                    pos = [wf[w] + off for w in widx]
                    nrm = np.linalg.norm(dB, axis=1, keepdims=True)
                    variants = {f"a{a:g}": a * dB for a in [0.0] + list(cfg["alphas"])}
                    for ri in range(cfg.get("n_random", 3)):
                        u = rng.standard_normal(dB.shape)
                        variants[f"randrot{ri}"] = nrm * u / np.linalg.norm(u, axis=1, keepdims=True)
                        z = rng.standard_normal(dB.shape)
                        variants[f"noise{ri}"] = z / np.linalg.norm(z, axis=1, keepdims=True) * nrm.mean()
                    variants["shuffit"] = dBs
                    if cfg.get("replace"):  # 2026-12-13: replacement contrast (stitch-style): B's positions := M(A_clean) vs M(A_flip)
                        sAc, sAf = D["states"][k][la]
                        mxa, myb = means[(dname, fam, la, lb)]
                        for tag, Wm in (("rep", W), ("repsh", Wsh)):
                            for side, sA in (("c", sAc[widx]), ("f", sAf[widx])):
                                mapped = sA if (Wm is None) else (sA - mxa) @ Wm + myb
                                variants[f"{tag}_{side}"] = mapped - hs64[pos]
                    for vn, add in variants.items():
                        mask = torch.zeros(T, dtype=torch.bool, device=dev)
                        mask[pos] = True
                        rows.append((mask, pos, add)); tags.append(f"{la}->{lb}|{g}|{vn}")
                rows.append((torch.zeros(T, dtype=torch.bool, device=dev), [], None)); tags.append("ref")
                B = len(rows)
                new = hs.expand(B, T, -1).clone()
                for r, (mask, pos, add) in enumerate(rows):
                    if add is not None:
                        new[r, pos] += torch.tensor(add, dtype=new.dtype, device=dev)
                mask = torch.stack([r[0] for r in rows])
                with replace_states(model, lb, mask, new):
                    lpb = last_logprobs(model, ids[1:].expand(B, T))
                mm = (lpb[:, a_c] - lpb[:, a_f]).cpu().numpy()
                for t, v in zip(tags[:-1], (mm[:-1] - mm[-1]) / gap):
                    rec["eff"][f"{dname}|{t}"] = float(v)
        results.append(rec)
        if pi % 10 == 0:
            log(f"[transplant] {name} {pi}/{len(pairs)} {fam} gap {gap:.2f}")
    del model
    return results


def summarise(results):
    acc = defaultdict(list)
    for r in results:
        if r["used"]:
            for k, v in r["eff"].items():
                d, lay, g, vn = k.split("|")
                vn = re.sub(r"(randrot|noise)\d+$", r"\1", vn)  # pool random draws
                acc[(r["key"], d, lay, g, vn)].append(v)
            if r.get("structured_E") is not None:
                acc[(r["key"], "structured")].append(r["structured_E"])
    return {"|".join(k): dict(mean=float(np.mean(v)), se=float(np.std(v) / np.sqrt(len(v))), n=len(v))
            for k, v in acc.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_rule_transplant.yaml")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--donors", default=None)
    ap.add_argument("--recipients", default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for k in ("donors", "recipients"):
        if getattr(a, k):
            cfg[k] = getattr(a, k).split(",")
    run = os.path.join(ROOT, "runs", cfg["name"] + ("-debug" if a.limit else ""))
    make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    rng = np.random.default_rng(cfg["seed"])
    # 2026-12-16 (H-085): opt-in held-out rule sets; the map-fitting corpus (corpus_texts) is unchanged
    items = [i for i in all_items(cfg["seed"], contrast=cfg.get("contrast_items", False),
                                  footprint=cfg.get("footprint_items", False)) if i["split"] in cfg["splits"]
             and f"{i['family']}/{i['rule']}" in cfg["rules"]]
    pairs = pair_items(items)
    cap = a.limit or cfg.get("max_pairs_per_rule")
    if cap:
        k = defaultdict(int); sel = []
        for p in pairs:
            key = f"{p[0]['family']}/{p[0]['rule']}"
            if k[key] < cap:
                sel.append(p); k[key] += 1
        pairs = sel
    log(f"[transplant] {len(pairs)} pairs; recipients {cfg['recipients']}; donors {cfg['donors']}")
    donors = {}
    for B in cfg["recipients"]:
        path = os.path.join(run, f"{B}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        for A in sorted(set(cfg["donors"]) | {B}):
            if A not in donors:
                donors[A] = donor_pass(A, pairs, cfg, log)
                log(f"[transplant] donor pass {A} done")
        res = run_recipient(B, {A: donors[A] for A in sorted(set(cfg["donors"]) | {B})}, pairs, cfg, log, rng)
        dump(dict(recipient=B, donors=list(donors), items=res, summary=summarise(res)), path)
        log(f"[transplant] recipient {B} done in {time.time() - t0:.0f}s")
