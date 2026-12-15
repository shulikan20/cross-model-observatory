"""SS-1: does a late 'which operand' direction mediate both the size and the position code? (docs/ss1_design.md)

Late direction at depth g (final position): mean over train twins of state(answer = operand 1) - state(answer = operand 2),
per rule family and pooled; rank-3 basis = top-3 right singular vectors of the stacked per-family directions.
Per readable target T (flipped val twin):
  patch      add T-matched code of source s at depth 0.75 (as CC-1, alpha 1; s = own and the cross-criterion code)
  med:<B>    same patch + project the late basis B out of the final-position state at depth g (same forward pass)
  late-only  on the CLEAN twin: project B out at g (damage check)
  dose       add beta * unit late direction * (median final-state norm) at g on the flipped twin; E signed so that
             positive = toward operand 1 (sign = +1 if the clean answer is operand 1, else -1)
B in {pooled rank 1, rank 3, each family's direction, 5 random rank-1, 5 random rank-3}.
"""
import argparse
import contextlib
import os
import time
from collections import Counter

import numpy as np
import torch
import yaml

from experiments.p2_code_generalise import qpos
from experiments.p2_rule_locus import last_logprobs
from experiments.p2_stitch import all_states, build_pairs, layer_for
from lab import models
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@contextlib.contextmanager
def edit(model, layer, fn):
    mod = models.hook_module(model, layer)

    def hook(module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        hs = fn(hs.clone())
        return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs
    h = mod.register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


def _first(p, tok, x, y):
    ix, iy = tok(" " + x, add_special_tokens=False)["input_ids"], tok(" " + y, add_special_tokens=False)["input_ids"]
    k = 0
    while k < min(len(ix), len(iy)) and ix[k] == iy[k]:
        k += 1
    if k < len(ix) and ix[k] == p["a_c"]:
        return True
    if k < len(iy) and iy[k] == p["a_c"]:
        return False
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_ss1.yaml")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    fams = cfg["targets"]
    tcfg = dict(cfg, splits=["train"], rules=[f"operator/{r}" for r in fams], max_pairs_per_rule=cfg["max_train_pairs_per_rule"])
    vcfg = dict(cfg, splits=[cfg["eval_split"]], rules=[f"operator/{r}" for r in fams], max_pairs_per_rule=cfg["max_pairs_per_rule"])
    for m in cfg["models"]:
        path = os.path.join(run, f"{m}.json")
        if os.path.exists(path):
            continue
        rng = np.random.default_rng(cfg["seed"])
        t0 = time.time()
        model, tok = models.load(m); dev = next(model.parameters()).device; L = models.n_layers(model)
        tp, vp = build_pairs(tcfg, tok), build_pairs(vcfg, tok)
        lc = layer_for(L, cfg["code_frac"])
        lates = {g: layer_for(L, g) for g in cfg["late_fracs"]}
        ls = sorted({lc} | set(lates.values()))
        TC = all_states(model, tok, [p["ic"] for p in tp], ls)
        TF = all_states(model, tok, [p["if_"] for p in tp], ls)
        code, fam_dir, nrm = {}, {}, {}
        for r in fams:
            idx = [i for i, p in enumerate(tp) if p["key"] == f"operator/{r}"]
            n = Counter(len(qpos(tp[i])) for i in idx).most_common(1)[0][0]
            code[r] = np.mean([(TC[i][lc] - TF[i][lc])[qpos(tp[i])] for i in idx if len(qpos(tp[i])) == n], 0).astype(np.float64)
            for g, l in lates.items():
                ds = []
                for i in idx:
                    f1 = _first(tp[i], tok, *[tp[i]["item"].split("||")[1].replace(" So ", "").rstrip(" =").split(" ")[j] for j in (0, 2)])
                    if f1 is None:
                        continue
                    d = (TC[i][l][-1] - TF[i][l][-1]).astype(np.float64)  # clean - flipped at the final position
                    ds.append(d if f1 else -d)  # oriented: operand-1 answer minus operand-2 answer
                fam_dir[(g, r)] = np.mean(ds, 0)
        for g, l in lates.items():
            nrm[g] = float(np.median([np.linalg.norm(TC[i][l][-1]) for i in range(len(tp))]))
        del TC, TF
        bases, geo = {}, {}
        for g in lates:
            D = np.stack([fam_dir[(g, r)] for r in fams])
            u = D.mean(0); bases[(g, "pool1")] = (u / np.linalg.norm(u))[None]
            bases[(g, "pool3")] = np.linalg.svd(D, full_matrices=False)[2][:3]
            for r in fams:
                v = fam_dir[(g, r)]; bases[(g, f"fam:{r}")] = (v / np.linalg.norm(v))[None]
            for j in range(cfg["n_rand"]):
                bases[(g, f"rand1_{j}")] = np.linalg.qr(rng.standard_normal((D.shape[1], 1)))[0].T
                bases[(g, f"rand3_{j}")] = np.linalg.qr(rng.standard_normal((D.shape[1], 3)))[0].T
            Dn = D / np.linalg.norm(D, axis=1, keepdims=True)
            geo[str(g)] = dict(fams=fams, cos=(Dn @ Dn.T).tolist())

        def run_lp(ids, edits):
            with contextlib.ExitStack() as st:
                for l, fn in edits:
                    st.enter_context(edit(model, l, fn))
                return last_logprobs(model, torch.tensor([ids], device=dev))[0]

        def proj_out(B):
            Bt = torch.tensor(B, dtype=torch.float32, device=dev)

            def fn(hs):
                x = hs[0, -1].float()
                hs[0, -1] = (x - (x @ Bt.T) @ Bt).to(hs.dtype)
                return hs
            return fn

        def add_at(P, V):
            Vt = torch.tensor(V, dtype=torch.float32, device=dev)

            def fn(hs):
                hs[0, P] = (hs[0, P].float() + Vt).to(hs.dtype)
                return hs
            return fn

        rows = []
        for p in vp:
            T = p["key"].split("/")[1]
            pr = (p["a_c"], p["a_f"])
            mg = lambda lp: float(lp[pr[0]] - lp[pr[1]])  # noqa: E731
            Mc, Mf = mg(run_lp(p["ic"], [])), mg(run_lp(p["if_"], []))
            q = p["item"].split("||")[1].replace(" So ", "").rstrip(" =").split(" ")
            f1 = _first(p, tok, q[0], q[2])
            row = dict(target=T, Mc=Mc, Mf=Mf, used=Mc - Mf >= cfg["min_gap"], first=f1, item=p.get("item"))
            if not row["used"] or f1 is None:
                rows.append(row); continue
            E = lambda M: (M - Mf) / (Mc - Mf)  # noqa: E731
            own = code[T]
            k = min(len(own), len(qpos(p)))
            P = list(range(len(p["if_"]) - k, len(p["if_"])))
            tn = np.linalg.norm(own[-k:])
            for s in [x for x in cfg["sources"] if x != T] + [T]:
                v = code[s][-min(len(code[s]), k):]
                if len(v) < k:
                    v = np.vstack([np.zeros((k - len(v), v.shape[1])), v])
                v = v * (tn / (np.linalg.norm(v) + 1e-12))
                nm = "own" if s == T else s
                pa = (lc, add_at(P, v))
                row[f"patch:{nm}"] = E(mg(run_lp(p["if_"], [pa])))
                for g, l in lates.items():
                    for bn in [b for (gg, b) in bases if gg == g]:
                        row[f"med:{nm}|{g}|{bn}"] = E(mg(run_lp(p["if_"], [pa, (l, proj_out(bases[(g, bn)]))])))
            for g, l in lates.items():
                for bn in [b for (gg, b) in bases if gg == g]:
                    row[f"late:{g}|{bn}"] = E(mg(run_lp(p["ic"], [(l, proj_out(bases[(g, bn)]))])))
                sign = 1 if f1 else -1
                for bn in ["pool1"] + [f"rand1_{j}" for j in range(cfg["n_rand"])]:
                    u = bases[(g, bn)][0]
                    for be in cfg["betas"]:
                        V = (be * nrm[g] * u)[None]
                        row[f"dose:{g}|{bn}|{be:g}"] = sign * E(mg(run_lp(p["if_"], [(l, add_at([len(p['if_']) - 1], V))])))
            rows.append(row)
        log(f"[ss1] {m} done ({time.time() - t0:.0f}s); layers code {lc} late {lates}")
        dump(dict(model=m, rows=rows, geo=geo, late_layers={str(g): l for g, l in lates.items()}), path)
        del model
    log("[ss1] done")


if __name__ == "__main__":
    main()
