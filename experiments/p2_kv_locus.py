"""K-locus (Block D, intervention targets beyond the residual stream): through which component and in which layers does
the in-context rule get from the rule tokens into the query positions? FINDINGS 2026-12-14 K-locus expectations.

Rule twins (clean / flipped rule text, same query; val split), within each model. Clean run patched with the FLIPPED twin's
component outputs, per band of layers (eighths of the depth, and all layers):
  kv_rule  k_proj and v_proj outputs at the rule positions (first differing token .. end of rule text): what every later
           position reads from the rule tokens via attention at those layers; the rule tokens' own residual stream is untouched
  attn_q   self-attention output (o_proj) at the query positions (after the rule text, through the answer prefix)
  mlp_q    MLP output at the query positions
Each with a size-matched noise control: the component's clean value plus |flipped - clean| per position along a fixed random
unit direction (one draw per item and component, the same across layers). Plus sham (kv_rule, all layers, own clean values).
Readout E = (M - M_flip) / (M_clean - M_flip) on the clean prompt: 1 = clean rule kept, 0 = fully flipped.
"""
import argparse
import os
import time

import numpy as np
import torch
import yaml

from experiments.p2_rule_locus import last_logprobs
from experiments.p2_stitch import build_pairs
from lab import models
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def comps(model, i):
    b = models.blocks(model)[i]
    if hasattr(b, "attention") and not hasattr(b, "self_attn"):  # GPT-NeoX (Pythia): fused QKV, so no k/v hooks
        return {"attn": b.attention.dense, "mlp": b.mlp}
    return {"k": b.self_attn.k_proj, "v": b.self_attn.v_proj, "attn": b.self_attn.o_proj, "mlp": b.mlp}


def run_hooks(model, ids, dev, capture=None, patch=None):
    """capture: {(i, name): positions} -> returns {(i, name): array [n_pos, dim]}; patch: {(i, name): (positions, array)}."""
    out, hs = {}, []
    for (i, nm), P in (capture or {}).items():
        def hook(mod, inp, o, key=(i, nm), P=P):
            out[key] = o[0, P].float().cpu().numpy().astype(np.float64)
        hs.append(comps(model, i)[nm].register_forward_hook(hook))
    for (i, nm), (P, V) in (patch or {}).items():
        t = torch.tensor(V, dtype=torch.float32, device=dev)

        def hook(mod, inp, o, P=P, t=t):
            o = o.clone(); o[0, P] = t.to(o.dtype); return o
        hs.append(comps(model, i)[nm].register_forward_hook(hook))
    try:
        lp = last_logprobs(model, torch.tensor([ids], device=dev))[0]
    finally:
        for h in hs:
            h.remove()
    return lp, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_kv_locus.yaml")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    vcfg = dict(cfg, splits=[cfg.get("eval_split", "val")], rules=[f"operator/{r}" for r in cfg["rules"]])
    rng = np.random.default_rng(cfg["seed"])
    nb = cfg["n_bands"]
    for m in cfg["models"]:
        path = os.path.join(run, f"{m}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(m); dev = next(model.parameters()).device; L = models.n_layers(model)
        bands = {f"b{j}": list(range(round(j * L / nb), round((j + 1) * L / nb))) for j in range(nb)}
        bands["all"] = list(range(L))
        vp = build_pairs(vcfg, tok)
        rows = []
        for p in vp:
            pr = (p["a_c"], p["a_f"])
            nr = len(p["ic"]) - len(p["after"]) + len(p["rest"])  # number of rule-text tokens
            R = list(range(p["diff"][0], nr))
            Q = list(range(nr, len(p["ic"])))
            cap = {(i, nm): (R if nm in ("k", "v") else Q) for i in range(L) for nm in ("k", "v", "attn", "mlp")}
            lpc, C = run_hooks(model, p["ic"], dev, capture=cap)
            lpf, F = run_hooks(model, p["if_"], dev, capture=cap)
            Mc, Mf = float(lpc[pr[0]] - lpc[pr[1]]), float(lpf[pr[0]] - lpf[pr[1]])
            row = dict(rule=p["key"].split("/")[1], Mc=Mc, Mf=Mf, nR=len(R), nQ=len(Q), used=Mc - Mf >= cfg["min_gap"])
            if not row["used"]:
                rows.append(row); continue
            E = lambda lp: (float(lp[pr[0]] - lp[pr[1]]) - Mf) / (Mc - Mf)
            # fixed random unit directions per component (same across layers)
            dim = {nm: C[(0, nm)].shape[1] for nm in ("k", "v", "attn", "mlp")}
            rdir = {}
            for nm in dim:
                r = rng.standard_normal((len(R) if nm in ("k", "v") else len(Q), dim[nm]))
                rdir[nm] = r / np.linalg.norm(r, axis=1, keepdims=True)
            noise = lambda key: C[key] + np.linalg.norm(F[key] - C[key], axis=1, keepdims=True) * rdir[key[1]]
            groups = {"kv_rule": ("k", "v"), "attn_q": ("attn",), "mlp_q": ("mlp",)}
            for bn, Ls in bands.items():
                for g, names in groups.items():
                    pos = lambda nm: R if nm in ("k", "v") else Q
                    row[f"{g}|{bn}"] = E(run_hooks(model, p["ic"], dev, patch={(i, nm): (pos(nm), F[(i, nm)]) for i in Ls for nm in names})[0])
                    row[f"{g}_noise|{bn}"] = E(run_hooks(model, p["ic"], dev, patch={(i, nm): (pos(nm), noise((i, nm))) for i in Ls for nm in names})[0])
            row["sham"] = E(run_hooks(model, p["ic"], dev, patch={(i, nm): (R, C[(i, nm)]) for i in range(L) for nm in ("k", "v")})[0])
            rows.append(row)
        log(f"[klocus] {m} done ({time.time() - t0:.0f}s), {sum(r['used'] for r in rows)}/{len(rows)} used")
        dump(dict(model=m, L=L, bands=bands, rows=rows), path)
        del model
    log("[klocus] done")


if __name__ == "__main__":
    main()
