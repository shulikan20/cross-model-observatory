"""VR-1b (plan 15.6; FINDINGS 2026-12-14 VR-1b expectations, H-066): can a language model USE the role that image-only
vision encoders bind to an object (VR-1a)? Location-blind: compared views of an object are matched in absolute height.

LM role vectors: the state of the object's last token in "Above the {y} there is a {x}." (x is the top one) or
"Below the {y} there is a {x}." (x is the bottom one), centred on that object's mean (within split).
Vision role vectors: VR-1a object rows (cache/vision_roles_v1), centred on that object's mean (within split).
Map M: ridge, vision role vector -> LM role vector, fit on 'fit'-object rows (each vision row paired with the LM
vector of the same object, partner and role).
Test (unseen objects, split from the command line): neutral prompt
    "In the picture there is a {x} and a {y}. The one on top is the"   candidates " {x}" / " {y}"
At layer l, the state of x's last token in the prompt gets + alpha * M(v) (or y's token, for y's rows).
A comparison = one object's top-role row and its bottom-role row from the same pair whose box centres differ by
<= 16 px in height (closest such pair of rows; objects with none are skipped). Correct if the top row's
d = logp(that object) - logp(the other) exceeds the bottom row's (ties 0.5; chance 0.5).
Sources: dinov2s, vit-sup (image-only); clip-vis (separate); vit-rand, coords (box x, y, w, h), randdir (random
direction with the dinov2 vector's norm) as floors; oracle (the LM's own role vector) as reference.
Layer: of fracs 0.25 / 0.5 / 0.75, the best oracle accuracy on fit-object comparisons; stop if < 0.70.

    python3 -m experiments.p2_vision_roles_lm --split explore
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from experiments.p2_com_budget import fit_map, noun_last
from experiments.p2_stitch import layer_for
from experiments.p2_vision_roles import CACHE, centre_by_object
from lab import models
from lab.data.relations import stimuli
from lab.runs import Logger, dump

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN = os.path.join(ROOT, "runs", "p2-vision-roles-lm")
SRC = ["dinov2s", "vit-sup", "clip-vis", "vit-rand", "coords"]


def comparisons(meta, idx, max_dy=16.0):
    """(top_row, bottom_row) per (pair, object) with closest heights, |dy| <= max_dy."""
    by = {}
    for i in idx:
        m = meta[i]; by.setdefault((m["pair"], m["obj"]), []).append(i)
    out = []
    for (pair, obj), rows in sorted(by.items()):
        T = [i for i in rows if meta[i]["top"]]; B = [i for i in rows if not meta[i]["top"]]
        h = lambda i: (meta[i]["box"][1] + meta[i]["box"][3]) / 2
        best = min(((abs(h(t) - h(b)), t, b) for t in T for b in B), default=None)
        if best and best[0] <= max_dy:
            out.append((best[1], best[2]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="explore")
    ap.add_argument("--models", default="qwen1.5b,smollm1.7b,olmo1b,qwen3b")
    ap.add_argument("--alphas", default="1,3")
    ap.add_argument("--n_fit_comp", type=int, default=80)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    os.makedirs(RUN, exist_ok=True); log = Logger(os.path.join(RUN, "log.txt"))
    meta = json.load(open(os.path.join(CACHE, "meta.json")))
    sid = {s["id"]: s for s in stimuli(n_jitter=4)}
    for m in meta:
        s = sid[m["scene"]]; m["pair"] = s["pair"]; m["partner"] = s["y"] if m["obj"] == s["x"] else s["x"]
        m["first"] = s["x"]; m["second"] = s["y"]
    fit = [i for i, m in enumerate(meta) if m["split"] == "fit"]; te = [i for i, m in enumerate(meta) if m["split"] == a.split]
    V = {}
    for e in SRC:
        X = (np.array([[m["box"][0], m["box"][1], m["box"][2] - m["box"][0], m["box"][3] - m["box"][1]] for m in meta], float)
             if e == "coords" else np.load(os.path.join(CACHE, f"{e}.npy")).astype(np.float64))
        Z = np.zeros_like(X); Z[fit] = centre_by_object(X, meta, fit)[fit]; Z[te] = centre_by_object(X, meta, te)[te]
        V[e] = Z
    comp_te = comparisons(meta, te)
    rng = np.random.default_rng(0)
    comp_fit_all = comparisons(meta, fit)
    comp_fit = [comp_fit_all[k] for k in rng.permutation(len(comp_fit_all))[: a.n_fit_comp]]
    log(f"[vr1b] {a.split}: {len(comp_te)} height-matched comparisons (fit sample {len(comp_fit)})")
    alphas = [float(x) for x in a.alphas.split(",")]
    for mname in a.models.split(","):
        out = os.path.join(RUN, f"{a.split}_{mname}.json")
        if os.path.exists(out):
            continue
        t0 = time.time()
        model, tok = models.load(mname); L = models.n_layers(model); dev = next(model.parameters()).device
        lays = sorted({layer_for(L, f) for f in (0.25, 0.5, 0.75)})

        def lm_role_states(obj, partner, top):
            text = f"{'Above' if top else 'Below'} the {partner} there is a {obj}."
            p, ids = noun_last(tok, text, obj)
            hs = model.base_model(input_ids=torch.tensor([ids], device=dev), output_hidden_states=True).hidden_states
            return {l: hs[l][0, p].float().cpu().numpy().astype(np.float64) for l in lays}
        cache = {}
        for i in fit + te:
            k = (meta[i]["obj"], meta[i]["partner"], meta[i]["top"])
            if k not in cache:
                cache[k] = lm_role_states(*k)
        rowsY = {}
        for l in lays:
            Yl = np.zeros((len(meta), next(iter(cache.values()))[l].shape[0]))
            for i in fit + te:
                Yl[i] = cache[(meta[i]["obj"], meta[i]["partner"], meta[i]["top"])][l]
            Z = np.zeros_like(Yl); Z[fit] = centre_by_object(Yl, meta, fit)[fit]; Z[te] = centre_by_object(Yl, meta, te)[te]
            rowsY[l] = Z
        maps = {(e, l): fit_map(V[e][fit], rowsY[l][fit], 0.1) for e in SRC for l in lays}
        log(f"[vr1b] {mname}: LM role states and maps ready ({time.time() - t0:.0f}s)")

        def d_score(i, l, vec):
            mt = meta[i]; other = mt["partner"]
            text = f"In the picture there is a {mt['first']} and a {mt['second']}. The one on top is the"
            enc = tok(text, return_offsets_mapping=True); ids = enc["input_ids"]
            pos_end = text.index(mt["obj"] if mt["obj"] == mt["first"] else f"and a {mt['obj']}") + (
                len(mt["obj"]) if mt["obj"] == mt["first"] else len(f"and a {mt['obj']}")) - 1
            pos = next(k for k, (s0, s1) in enumerate(enc["offset_mapping"]) if s0 <= pos_end < s1)
            mod = models.hook_module(model, l); t = torch.tensor(vec, dtype=torch.float32)

            def hook(module, inputs, output):
                hs = output[0] if isinstance(output, tuple) else output
                hs = hs.clone(); hs[0, pos] = hs[0, pos] + t.to(hs.dtype).to(hs.device)
                return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs
            h = mod.register_forward_hook(hook); res = []
            try:
                for c in (mt["obj"], other):
                    ci = tok(" " + c, add_special_tokens=False)["input_ids"]
                    lp = torch.log_softmax(model(torch.tensor([ids + ci], device=dev)).logits[0, len(ids) - 1:-1].float(), -1)
                    res.append(float(sum(lp[k, tt] for k, tt in enumerate(ci))))
            finally:
                h.remove()
            return res[0] - res[1]

        def acc(comps, l, vecf):
            sc = []
            for (ti, bi) in comps:
                dt, db = d_score(ti, l, vecf(ti)), d_score(bi, l, vecf(bi))
                sc.append(1.0 if dt > db else (0.5 if dt == db else 0.0))
            return float(np.mean(sc))
        orc = {l: acc(comp_fit, l, lambda i, l=l: rowsY[l][i]) for l in lays}
        lsel = max(lays, key=lambda l: orc[l])
        log(f"[vr1b] {mname}: oracle on fit comparisons {orc} -> layer {lsel}")
        res = dict(model=mname, L=L, split=a.split, oracle_fit=orc, layer=lsel, n=len(comp_te), acc={})
        if orc[lsel] < 0.70:
            res["stopped"] = "oracle < 0.70: insufficient measurement sensitivity"
            dump(res, out); del model; continue
        res["acc"]["oracle"] = acc(comp_te, lsel, lambda i: rowsY[lsel][i])
        for al in alphas:
            for e in SRC:
                res["acc"][f"{e}|a{al:g}"] = acc(comp_te, lsel, lambda i, e=e: al * maps[(e, lsel)](V[e][i][None])[0])
            def rdv(i):  # a random direction per row (seeded by the row index, not by its role), dinov2-mapped norm
                r = np.random.default_rng(10_000 + i).standard_normal(rowsY[lsel].shape[1])
                return al * np.linalg.norm(maps[("dinov2s", lsel)](V["dinov2s"][i][None])[0]) * r / np.linalg.norm(r)
            res["acc"][f"randdir|a{al:g}"] = acc(comp_te, lsel, rdv)
            log(f"[vr1b] {mname} a={al:g}: " + " ".join(f"{k.split('|')[0]} {v:.2f}" for k, v in res["acc"].items() if k.endswith(f"a{al:g}")))
        dump(res, out)
        del model
    log("[vr1b] done")


if __name__ == "__main__":
    main()
