"""Dyn-4: where does symbol capture happen? Patch the question's attention / MLP outputs, band by band, from a context in
which the queried rule T is the only rule (T selected) into the captured context "T rule + S rule + question".
FINDINGS 2026-12-14 Dyn-4 expectations (H-059).

Items: (x, y) and a symbol pair (sT, sS) drawn from SYMS (T and S keep their wordings; only symbols vary).
Questions: apply " So x sT y ="  (candidates: T clean / T flipped / S X / S Y answers, full strings)
           report " In other words, a sT b means"  (candidates: the four wordings)
Readout: T share = softmax over the four candidates, mass on T's two candidates (apply) or T's given wording (report).
Conditions per band (eighths of depth, plus all layers), at the question's positions (aligned from the end):
  attn_T   o_proj output from the T-only donor        mlp_T   MLP output from the T-only donor
  attn_S   o_proj output from an S-only donor (control: S rule alone, the same question)
  noise    o_proj output + |donor_T - own| per position along a fixed random unit direction (size-matched)
Baselines: captured (no patch), T-only, S-only.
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
SYMS = ["※", "⊗", "♯", "⌘", "☆", "◆", "⊞", "♮"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_dyn_locus.yaml")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    rng = np.random.default_rng(cfg["seed"])
    for m in cfg["models"]:
        path = os.path.join(run, f"{m}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(m); dev = next(model.parameters()).device; L = models.n_layers(model)
        nb = cfg["n_bands"]
        bands = {f"b{j}": list(range(round(j * L / nb), round((j + 1) * L / nb))) for j in range(nb)}
        bands["all"] = list(range(L))

        def run_lp(prompt_ids, cont_ids, capture=None, patch=None):
            """Sum log-prob of cont_ids after prompt_ids; capture {(i, nm): P} -> arrays; patch {(i, nm): (P, V)}."""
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
        S, T = SPEC[cfg["S"]], SPEC[cfg["T"]]
        sp = _split([(x, y) for x in range(1, 10) for y in range(1, 10)], cfg["seed"] + T[2])
        pool = [(x, y) for (x, y) in sp[cfg.get("eval_split", "val")]
                if len({T[3](x, y), T[4](x, y), S[3](x, y), S[4](x, y)}) == 4 and min(T[4](x, y), S[4](x, y)) >= 0]
        sympairs = [(s1, s2) for s1 in SYMS for s2 in SYMS if s1 != s2]
        rows = []
        for it in range(cfg["n_items"]):
            sT, sS = sympairs[rng.integers(len(sympairs))]
            if cfg.get("library_syms"):  # Dyn-4b (2026-12-14): the rules' own symbols, as in Dyn-2/3
                sT, sS = T[1], S[1]
            x, y = pool[it % len(pool)]
            v = "c" if it % 2 == 0 else "f"   # T's given wording alternates
            tw = T[5] if v == "c" else T[6]
            sent = lambda s, w: f"In Zeta arithmetic, a {s} b means {w}."
            tctx, sctx = sent(sT, tw), sent(sS, S[5])
            for task in cfg["tasks"]:
                if task == "apply":
                    q = f" So {x} {sT} {y} ="
                    cands = [" " + str(T[3](x, y)), " " + str(T[4](x, y)), " " + str(S[3](x, y)), " " + str(S[4](x, y))]
                    own = [0, 1]
                else:
                    q = f" In other words, a {sT} b means"
                    cands = [" " + T[5] + ".", " " + T[6] + ".", " " + S[5] + ".", " " + S[6] + "."]
                    own = [0] if v == "c" else [1]
                ids = {k: models.encode(tok, c + q) for k, c in (("cap", tctx + " " + sctx), ("T", tctx), ("S", sctx))}
                nq = len(models.encode(tok, tctx + q)) - len(models.encode(tok, tctx))
                nq = min(nq, len(ids["S"]) - 1)
                cid = [tok(c, add_special_tokens=False)["input_ids"] for c in cands]
                share = lambda sc: float(np.exp(np.array(sc) - max(sc))[own].sum() / np.exp(np.array(sc) - max(sc)).sum())
                row = dict(task=task, ab=(x, y), syms=(sT, sS), v=v)
                scores = {}
                for k in ("cap", "T", "S"):
                    scores[f"base|{k}"] = []
                conds = [(c, b) for b in bands for c in ("attn_T", "mlp_T", "attn_S", "noise")]
                for cnd in conds:
                    scores[cnd] = []
                for ci in cid:
                    # positions: the question tokens plus every continuation token that predicts a later one
                    # (2026-12-14 fix after the smoke run: answer-prefix tokens read the context too)
                    P = {k: list(range(len(i) - nq, len(i) + len(ci) - 1)) for k, i in ids.items()}
                    capT = {(i, nm): P["T"] for i in range(L) for nm in ("attn", "mlp")}
                    sT_, DT = run_lp(ids["T"], ci, capture=capT)
                    sS_, DS = run_lp(ids["S"], ci, capture={(i, "attn"): P["S"] for i in range(L)})
                    sC_, OWN = run_lp(ids["cap"], ci, capture={(i, "attn"): P["cap"] for i in range(L)})
                    scores["base|T"].append(sT_); scores["base|S"].append(sS_); scores["base|cap"].append(sC_)
                    for (cond, bn) in conds:
                        patch = {}
                        for i in bands[bn]:
                            if cond == "attn_T":
                                patch[(i, "attn")] = (P["cap"], DT[(i, "attn")])
                            elif cond == "mlp_T":
                                patch[(i, "mlp")] = (P["cap"], DT[(i, "mlp")])
                            elif cond == "attn_S":
                                patch[(i, "attn")] = (P["cap"], DS[(i, "attn")])
                            else:
                                u = np.random.default_rng(cfg["seed"] * 1000 + it).standard_normal(DT[(i, "attn")].shape[1])
                                u /= np.linalg.norm(u)
                                dn = np.linalg.norm(DT[(i, "attn")] - OWN[(i, "attn")], axis=1, keepdims=True)
                                patch[(i, "attn")] = (P["cap"], OWN[(i, "attn")] + dn * u[None])
                        scores[(cond, bn)].append(run_lp(ids["cap"], ci, patch=patch)[0])
                for k, sc in scores.items():
                    row[k if isinstance(k, str) else f"{k[0]}|{k[1]}"] = share(sc)
                rows.append(row)
            if it % 4 == 3:
                log(f"[dloc] {m} item {it + 1}/{cfg['n_items']} ({time.time() - t0:.0f}s)")
        dump(dict(model=m, L=L, bands={k: v for k, v in bands.items()}, rows=rows), path)
        del model
    log("[dloc] done")


if __name__ == "__main__":
    main()
