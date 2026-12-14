"""SC-3: are the selection band (attention ~55% depth) and the result band (MLP ~80%) NECESSARY in unpatched runs?
(FINDINGS 2026-12-14 SC-3 expectations, H-068). SC-1 (H-064) showed only sufficiency: patching them from a donor moves
the rule or the result.

Recipient (plain, no capture): "In Zeta arithmetic, a sT b means {T wording}. So x sT y =" with T's wording alternating
clean/flipped across items.
Ablation source: the SAME question after K other rules' clean wordings, all written with T's symbol sT (rule-agnostic
average). Per band (eighths) and component (attn = o_proj output, mlp), at post positions (from the final "=" on, plus
continuation positions):
  mean   replace the recipient's outputs with the mean of the K other-rule contexts' outputs (mean ablation)
  noise  recipient's own outputs + a random direction per position with the same norm as (mean - own)  (norm-matched)
  sham   recipient's own outputs written back (band 'all' only; must equal base)
Readout: softmax over full answers: T-own(x,y), T-other-wording(x,y), and the K other rules' answers on (x,y).
R = share of T-own.
Amendment (2026-12-14, after the design-check smoke, before any full-run data; FINDINGS SC-3 amendment): the other-rule
contexts are mostly not followed by small models, so their mean is the model's DEFAULT answer, not a rule-free state.
Every operand pair is therefore run with both wordings, a no-rule prompt ("So x sT y =") records the default answer,
and the scorer uses only items whose own answer differs from that default.
Amendment 2 (same day, after smoke2, before any full-run data): the bare no-rule prompt's default (a*b) differs from the
other-rule contexts' (a+b). "Default" is therefore defined by the ablation SOURCES: their own answer shares (src0..srcK-1)
are recorded, and an item is informative if the mean source share of the recipient's own answer is not the largest.
"""
import argparse
import os
import time

import numpy as np
import torch
import yaml

from experiments.p2_dyn_conflict import SPEC
from experiments.p2_kv_locus import comps
from lab import models
from lab.data.rules import _split
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def noise_like(own, mean, rng):
    """Per-position random direction scaled to ||mean - own|| (norm-matched control)."""
    d = mean - own
    r = rng.standard_normal(own.shape)
    r *= (np.linalg.norm(d, axis=-1, keepdims=True) / np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-12))
    return own + r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_select_necessity.yaml")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    for m in cfg["models"]:
        path = os.path.join(run, f"{m}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(m); dev = next(model.parameters()).device; L = models.n_layers(model)
        nb = cfg["n_bands"]
        bands = {f"b{j}": list(range(round(j * L / nb), round((j + 1) * L / nb))) for j in range(nb)}
        bands["all"] = list(range(L))
        rng = np.random.default_rng(cfg["seed"])

        def run_lp(prompt_ids, cont_ids, capture=None, patch=None):
            out, hs = {}, []
            for (i, nm), P in (capture or {}).items():
                def hk(mod, inp, o, key=(i, nm), P=P):
                    out[key] = o[0, P].float().cpu().numpy().astype(np.float64)
                hs.append(comps(model, i)[nm].register_forward_hook(hk))
            for (i, nm), (P, V) in (patch or {}).items():
                t = torch.tensor(V, dtype=torch.float32, device=dev)

                def hk(mod, inp, o, P=P, t=t):
                    o = o.clone(); o[0, P] = t.to(o.dtype); return o
                hs.append(comps(model, i)[nm].register_forward_hook(hk))
            try:
                ids = prompt_ids + cont_ids
                lp = torch.log_softmax(model(torch.tensor([ids], device=dev)).logits[0, len(prompt_ids) - 1:-1].float(), -1)
                s = float(sum(lp[k, t] for k, t in enumerate(cont_ids)))
            finally:
                for h in hs:
                    h.remove()
            return s, out

        rows = []
        for rule in cfg["rules"]:
            T = SPEC[rule]; sT = T[1]
            others = [SPEC[o] for o in cfg["others"] if o != rule][: cfg["K"]]
            sp = _split([(x, y) for x in range(1, 10) for y in range(1, 10)], cfg["seed"] + T[2])
            pool = [(x, y) for (x, y) in sp[cfg.get("eval_split", "val")] if T[3](x, y) != T[4](x, y)]
            for it in range(2 * cfg["n_items"]):   # 2026-12-14 amendment: every operand pair with BOTH wordings
                x, y = pool[(it // 2) % len(pool)]
                v = "c" if it % 2 == 0 else "f"
                own, oth = (T[3](x, y), T[4](x, y)) if v == "c" else (T[4](x, y), T[3](x, y))
                vals = [own, oth] + [o[3](x, y) for o in others]
                cands, seen = [], set()
                for c in vals:
                    if c not in seen:
                        seen.add(c); cands.append(" " + str(c))
                cid = [tok(c, add_special_tokens=False)["input_ids"] for c in cands]
                sent = lambda w: f"In Zeta arithmetic, a {sT} b means {w}."
                q = f" So {x} {sT} {y} ="
                rec = models.encode(tok, sent(T[5] if v == "c" else T[6]) + q)
                srcs = [models.encode(tok, sent(o[5]) + q) for o in others]
                norule = models.encode(tok, q.strip())   # amendment: the model's default answer without any rule
                sc = {}
                for ci in cid:
                    post = lambda i: list(range(len(i) - 1, len(i) + len(ci) - 1))
                    cap = lambda i: {(l, nm): post(i) for l in range(L) for nm in ("attn", "mlp")}
                    base, OWN = run_lp(rec, ci, capture=cap(rec))
                    sc.setdefault("base", []).append(base)
                    sc.setdefault("norule", []).append(run_lp(norule, ci)[0])
                    outs = [run_lp(s, ci, capture=cap(s)) for s in srcs]
                    caps = [o[1] for o in outs]
                    for j, o in enumerate(outs):   # amendment 2: the ablation sources' own answers
                        sc.setdefault(f"src{j}", []).append(o[0])
                    MEAN = {k: np.mean([c[k] for c in caps], 0) for k in OWN}
                    P = post(rec)
                    sc.setdefault("sham", []).append(
                        run_lp(rec, ci, patch={(l, nm): (P, OWN[(l, nm)]) for l in range(L) for nm in ("attn", "mlp")})[0])
                    for comp in ("attn", "mlp"):
                        for bn, Ls in bands.items():
                            sc.setdefault(f"{comp}|mean|{bn}", []).append(
                                run_lp(rec, ci, patch={(l, comp): (P, MEAN[(l, comp)]) for l in Ls})[0])
                            sc.setdefault(f"{comp}|noise|{bn}", []).append(
                                run_lp(rec, ci, patch={(l, comp): (P, noise_like(OWN[(l, comp)], MEAN[(l, comp)], rng))
                                                       for l in Ls})[0])
                row = dict(rule=rule, ab=(x, y), v=v, cands=cands)
                for k, s in sc.items():
                    e = np.exp(np.array(s) - max(s)); e /= e.sum()
                    row[k] = [float(u) for u in e]
                rows.append(row)
                log(f"[sn] {m} {rule} item {it + 1}/{2 * cfg['n_items']} ({time.time() - t0:.0f}s)")
        dump(dict(model=m, L=L, bands=bands, rows=rows), path)
        del model
    log("[sn] done")


if __name__ == "__main__":
    main()
