"""M1b (Block M, H-041 follow-up): is the STORED content at the fact tokens form-invariant before retrieval?

M1 patched only the question-frame positions and saw content only after retrieval (f 0.9). Here the target fact's
own tokens are steered. Spans differ in length across forms, so a difference vector is ADDED to every token of the
target-fact span of recipient form X (value v2):
    d_Y = mean_span(Y, v1) - mean_span(Y, v2)   at layer round(f*L)
    E = (M_patched - M_X,v2) / (M_X,v1 - M_X,v2), alpha in {1, 2, 4}
Y = X is the same-form reference. Controls: wrong content (d from another content in form Y whose value pair is
disjoint from this one), random direction with |d_Y|'s norm.

    python3 -m experiments.m1b_stored --config configs/m1b_stored.yaml [--smoke]
"""
import argparse, os, time

import numpy as np
import torch
import yaml

from experiments.m1_forms import free_cache
from experiments.p2_rule_locus import last_logprobs
from experiments.p2_stitch import all_states, layer_for
from lab import models
from lab.data.meaning_forms import FORMS, contents, fact, prompt
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def span(tok, c, F, w):
    """Token indices of the target fact inside the prompt (by character offsets)."""
    facts, q = prompt(c, F, w)
    text = facts + q
    v = c[w]
    tf = fact(F, c["rel"], c["entity"], v[0], v[1])
    s = facts.index(tf); e = s + len(tf)
    enc = tok(text, return_offsets_mapping=True)
    idx = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if b > s and a < e and b > a]
    return enc["input_ids"], idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/m1b_stored.yaml")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.smoke:
        cfg = dict(cfg, name=cfg["name"] + "-smoke", models=["qwen0.5b"], max_contents=3)
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    C = [c for c in contents(cfg["seed"]) if c["split"] in cfg["splits"]][: cfg.get("max_contents")]
    rng = np.random.default_rng(cfg["seed"])
    for m in cfg["models"]:
        path = os.path.join(run, f"{m}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(m); L = models.n_layers(model); dev = next(model.parameters()).device
        layers = sorted({layer_for(L, f) for f in cfg["fracs"]}); lay_f = {layer_for(L, f): f for f in cfg["fracs"]}
        mod = {l: models.hook_module(model, l) for l in layers}

        def margin(ids, pr, layer=None, P=None, vec=None):
            x = torch.tensor([ids], device=dev)
            if layer is None:
                lp = last_logprobs(model, x)[0]
            else:
                v = torch.tensor(vec, dtype=torch.float32, device=dev)

                def hook(module, inputs, output):
                    hs = output[0] if isinstance(output, tuple) else output
                    hs = hs.clone(); hs[0, P] = hs[0, P] + v.to(hs.dtype)
                    return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs
                h = mod[layer].register_forward_hook(hook)
                try:
                    lp = last_logprobs(model, x)[0]
                finally:
                    h.remove()
            return float(lp[pr[0]] - lp[pr[1]])

        # pass 1: span-mean differences per content, form, layer
        info, Dm = {}, {}
        for ci, c in enumerate(C):
            a1 = tok(" " + c["v1"][0], add_special_tokens=False)["input_ids"][0]
            a2 = tok(" " + c["v2"][0], add_special_tokens=False)["input_ids"][0]
            if a1 == a2:
                continue
            sp = {(F, w): span(tok, c, F, w) for F in FORMS for w in ("v1", "v2")}
            keys = list(sp)
            S = dict(zip(keys, all_states(model, tok, [sp[k][0] for k in keys], layers)))
            for l in layers:
                for F in FORMS:
                    Dm[(ci, F, l)] = (S[(F, "v1")][l][sp[(F, "v1")][1]].mean(0) - S[(F, "v2")][l][sp[(F, "v2")][1]].mean(0)).astype(np.float64)
            info[ci] = dict(pr=(a1, a2), sp=sp)
            free_cache()
        rows = []
        cis = sorted(info)
        for ci in cis:
            c, pr, sp = C[ci], info[ci]["pr"], info[ci]["sp"]
            pairset = {c["v1"][0], c["v2"][0]}
            wrong = [cj for cj in cis if cj != ci and C[cj]["rel"] == c["rel"] and not ({C[cj]["v1"][0], C[cj]["v2"][0]} & pairset)]
            for X in FORMS:
                ids, P = sp[(X, "v2")]
                Mc, Mf = margin(sp[(X, "v1")][0], pr), margin(ids, pr)
                row = dict(content=ci, rel=c["rel"], entity=c["entity"], X=X, Mc=Mc, Mf=Mf, span_len=len(P))
                if Mc - Mf < cfg["min_gap"]:
                    row["used"] = False; rows.append(row); continue
                row["used"] = True
                Yc = [F for F in FORMS if F != X][int(rng.integers(len(FORMS) - 1))]
                cj = wrong[int(rng.integers(len(wrong)))] if wrong else None
                row["ctrl_form"] = Yc
                for l in layers:
                    f = lay_f[l]
                    for al in cfg["alphas"]:
                        for Y in FORMS:
                            dY = Dm[(ci, Y, l)]
                            if cfg.get("norm_match"):  # 2026-12-14: rescale donor difference to the recipient's own |d_X|
                                dY = dY * np.linalg.norm(Dm[(ci, X, l)]) / np.linalg.norm(dY)
                            row[f"E|{f}|{al}|{Y}"] = (margin(ids, pr, l, P, al * dY) - Mf) / (Mc - Mf)
                            if al == cfg["alphas"][0]:
                                row[f"dnorm|{f}|{Y}"] = float(np.linalg.norm(Dm[(ci, Y, l)]) / np.linalg.norm(Dm[(ci, X, l)]))
                                row[f"dcos|{f}|{Y}"] = float(Dm[(ci, Y, l)] @ Dm[(ci, X, l)] / np.linalg.norm(Dm[(ci, Y, l)]) / np.linalg.norm(Dm[(ci, X, l)]))
                        d = Dm[(ci, Yc, l)]
                        u = rng.standard_normal(d.shape); u *= np.linalg.norm(d) / np.linalg.norm(u)
                        row[f"rand|{f}|{al}"] = (margin(ids, pr, l, P, al * u) - Mf) / (Mc - Mf)
                        if cj is not None:
                            row[f"wrong|{f}|{al}"] = (margin(ids, pr, l, P, al * Dm[(cj, Yc, l)]) - Mf) / (Mc - Mf)
                rows.append(row)
            free_cache()
            if ci % 6 == 0:
                log(f"[m1b] {m} content {ci + 1}/{len(C)}")
        dump(dict(model=m, n_layers=L, rows=rows), path)
        log(f"[m1b] {m} done {time.time() - t0:.0f}s")
        del model; free_cache()
    log("[m1b] done")


if __name__ == "__main__":
    main()
