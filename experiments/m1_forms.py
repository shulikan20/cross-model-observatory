"""M1 (Block M, H-041): is content the same inside a model whatever form expressed it, geometrically AND functionally?

For each content (entity, relation, value twins v1/v2 + a distractor fact) and each of six forms (sentence,
paraphrase, list, json, german, story), the prompt = two facts in that form + an identical English question frame.

Function (within model, no maps):
  On recipient form X with value v2, replace the states at the question-frame positions (identical tokens in all
  forms, aligned from the end) at layer round(f*L) with the states from donor form Y with value v1.
  E = (M_patched - M_X,v2) / (M_X,v1 - M_X,v2), M = logp(first token of v1) - logp(first token of v2).
  Y = X is the same-form reference. Controls: donor (Y', v2) for a random Y' != X (form change, same value) and
  norm-matched random noise (|s(Y',v1) - s(X,v2)| per position).
Geometry: cosine of the final-position twin difference d = s(v1) - s(v2) between forms (same content), with a
  baseline against a different content's difference.

    python3 -m experiments.m1_forms --config configs/m1_forms.yaml [--smoke]
"""
import argparse, gc, os, time

import numpy as np
import torch
import yaml

from experiments.p2_rule_locus import last_logprobs, replace_states
from experiments.p2_stitch import all_states, layer_for
from lab import models
from lab.data.meaning_forms import FORMS, contents, prompt
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def free_cache():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def common_suffix(seqs):
    n = min(map(len, seqs))
    k = 0
    while k < n and all(s[-1 - k] == seqs[0][-1 - k] for s in seqs):
        k += 1
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/m1_forms.yaml")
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
        layers = sorted({layer_for(L, f) for f in cfg["fracs"]})
        lay_f = {layer_for(L, f): f for f in cfg["fracs"]}

        def margin(ids, pr, layer=None, Q=None, vecs=None):
            x = torch.tensor([ids], device=dev)
            if layer is None:
                lp = last_logprobs(model, x)[0]
            else:
                T = len(ids); mask = torch.zeros(1, T, dtype=torch.bool); mask[0, Q] = True
                new = torch.zeros(1, T, vecs.shape[1]); new[0, Q] = torch.tensor(vecs, dtype=torch.float32)
                with replace_states(model, layer, mask.to(dev), new.to(dev)):
                    lp = last_logprobs(model, x)[0]
            return float(lp[pr[0]] - lp[pr[1]])

        rows, D = [], {}
        for ci, c in enumerate(C):
            a1 = tok(" " + c["v1"][0], add_special_tokens=False)["input_ids"][0]
            a2 = tok(" " + c["v2"][0], add_special_tokens=False)["input_ids"][0]
            if a1 == a2:
                continue
            pr = (a1, a2)
            ids = {(F, w): models.encode(tok, "".join(prompt(c, F, w))) for F in FORMS for w in ("v1", "v2")}
            nq = common_suffix(list(ids.values()))
            S = dict(zip(ids, all_states(model, tok, list(ids.values()), layers)))
            M = {k: margin(v, pr) for k, v in ids.items()}
            for l in layers:
                D[(ci, l)] = {F: (S[(F, "v1")][l][-1] - S[(F, "v2")][l][-1]).astype(np.float64) for F in FORMS}
            for X in FORMS:
                Mc, Mf = M[(X, "v1")], M[(X, "v2")]
                row = dict(content=ci, rel=c["rel"], entity=c["entity"], X=X, Mc=Mc, Mf=Mf, nq=nq)
                if Mc - Mf < cfg["min_gap"]:
                    row["used"] = False; rows.append(row); continue
                row["used"] = True
                T = len(ids[(X, "v2")]); Q = list(range(T - nq, T))
                Yc = [F for F in FORMS if F != X][int(rng.integers(len(FORMS) - 1))]
                row["ctrl_form"] = Yc
                for l in layers:
                    f = lay_f[l]
                    base = S[(X, "v2")][l][Q]
                    for Y in FORMS:
                        don = S[(Y, "v1")][l][-nq:]
                        row[f"E|{f}|{Y}"] = (margin(ids[(X, "v2")], pr, l, Q, don) - Mf) / (Mc - Mf)
                    sv = S[(Yc, "v2")][l][-nq:]
                    row[f"sameval|{f}"] = (margin(ids[(X, "v2")], pr, l, Q, sv) - Mf) / (Mc - Mf)
                    dn = np.linalg.norm(S[(Yc, "v1")][l][-nq:] - base, axis=1, keepdims=True)
                    u = rng.standard_normal(base.shape); u /= np.linalg.norm(u, axis=1, keepdims=True)
                    row[f"noise|{f}"] = (margin(ids[(X, "v2")], pr, l, Q, base + u * dn) - Mf) / (Mc - Mf)
                rows.append(row)
            free_cache()
            if ci % 6 == 0:
                log(f"[m1] {m} content {ci + 1}/{len(C)} nq={nq}")
        geo = {}
        for l in layers:
            f = lay_f[l]
            cs = sorted({ci for ci, ll in D if ll == l})
            for X in FORMS:
                for Y in FORMS:
                    if X == Y:
                        continue
                    same, base = [], []
                    for i, ci in enumerate(cs):
                        dx, dy = D[(ci, l)][X], D[(ci, l)][Y]
                        same.append(dx @ dy / np.linalg.norm(dx) / np.linalg.norm(dy))
                        cj = cs[(i + 1) % len(cs)]
                        dz = D[(cj, l)][Y]
                        base.append(dx @ dz / np.linalg.norm(dx) / np.linalg.norm(dz))
                    geo[f"{f}|{X}|{Y}"] = dict(same=float(np.median(same)), base=float(np.median(base)))
        dump(dict(model=m, n_layers=L, layers={str(l): lay_f[l] for l in layers}, rows=rows, geo=geo), path)
        log(f"[m1] {m} done {time.time() - t0:.0f}s")
        del model; free_cache()
    log("[m1] done")


if __name__ == "__main__":
    main()
