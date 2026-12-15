"""SS-2: where does a rule code's effect travel after depth 0.75? (restore-path test; follow-up to SS-1)

Per readable target T (flipped val twin), own code added at depth 0.75 as in CC-1/SS-1 (alpha 1, last k positions).
At each late depth g (final position = last token):
  rf:g     restore the final-position state at g to its unpatched value  -> what survives is carried by other positions
  rnf:g    restore every non-final position at g to its unpatched value   -> what survives is carried by the final position
  pd:g     project out the unit train-mean patch-induced delta of T's own code at the final position
  pdx:g    project out the unit train-mean patch-induced delta of the other criterion's reference code
  prand:g_j  project out a random unit direction (j < n_rand)
  pu:g     project out the item's own answer direction (gain-scaled W_U[a_clean] - W_U[a_flipped]); pu2:g the span of both
           rows (rank 2); purand:g_j the same for two random vocabulary tokens
  pk:k     (at rank_frac only) project out the top-k right singular vectors of T's stacked train deltas; pkrand:k_j random rank-k
The train-mean delta of family r = mean over train twins of r of (patched - unpatched) final-position state at g.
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
from experiments.p2_ss1 import _first, edit
from experiments.p2_stitch import all_states, build_pairs, layer_for
from lab import models
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SIZE = {"maxmin", "mm2", "an_big", "nm_more"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_ss2.yaml")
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
        TC = all_states(model, tok, [p["ic"] for p in tp], [lc])
        TF = all_states(model, tok, [p["if_"] for p in tp], [lc])
        code = {}
        for r in fams:
            idx = [i for i, p in enumerate(tp) if p["key"] == f"operator/{r}"]
            n = Counter(len(qpos(tp[i])) for i in idx).most_common(1)[0][0]
            code[r] = np.mean([(TC[i][lc] - TF[i][lc])[qpos(tp[i])] for i in idx if len(qpos(tp[i])) == n], 0).astype(np.float64)
        del TC, TF

        def add_at(P, V):
            Vt = torch.tensor(V, dtype=torch.float32, device=dev)

            def fn(hs):
                hs[0, P] = (hs[0, P].float() + Vt).to(hs.dtype)
                return hs
            return fn

        def capture(store, l):
            def fn(hs):
                store[l] = hs[0].float().clone()
                return hs
            return fn

        def restore(saved, which):
            def fn(hs):
                if which == "final":
                    hs[0, -1] = saved[-1].to(hs.dtype)
                else:
                    hs[0, :-1] = saved[:-1].to(hs.dtype)
                return hs
            return fn

        def proj_out(u):
            ut = torch.tensor(u, dtype=torch.float32, device=dev)

            def fn(hs):
                x = hs[0, -1].float()
                hs[0, -1] = (x - (x @ ut) * ut).to(hs.dtype)
                return hs
            return fn

        def proj_outk(B):
            Bt = torch.tensor(B, dtype=torch.float32, device=dev)

            def fn(hs):
                x = hs[0, -1].float()
                hs[0, -1] = (x - (x @ Bt.T) @ Bt).to(hs.dtype)
                return hs
            return fn

        def run_lp(ids, edits):
            with contextlib.ExitStack() as st:
                for l, fn in edits:
                    st.enter_context(edit(model, l, fn))
                return last_logprobs(model, torch.tensor([ids], device=dev))[0]

        def patch_vec(src, T, p):
            own = code[T]
            k = min(len(own), len(qpos(p)))
            P = list(range(len(p["if_"]) - k, len(p["if_"])))
            v = code[src][-min(len(code[src]), k):]
            if len(v) < k:
                v = np.vstack([np.zeros((k - len(v), v.shape[1])), v])
            v = v * (np.linalg.norm(own[-k:]) / (np.linalg.norm(v) + 1e-12))
            return P, v

        def deltas(p, src, T):
            P, v = patch_vec(src, T, p)
            base, pat = {}, {}
            run_lp(p["if_"], [(l, capture(base, l)) for l in lates.values()])
            run_lp(p["if_"], [(lc, add_at(P, v))] + [(l, capture(pat, l)) for l in lates.values()])
            return base, pat, (P, v)

        # train-mean patch-induced deltas at the final position, per family (own code on own train twins)
        mdel, svb = {}, {}
        for r in fams:
            idx = [i for i, p in enumerate(tp) if p["key"] == f"operator/{r}"][: cfg["n_delta_items"]]
            acc = {g: [] for g in lates}
            for i in idx:
                base, pat, _ = deltas(tp[i], r, r)
                for g, l in lates.items():
                    acc[g].append((pat[l][-1] - base[l][-1]).double().cpu().numpy())
            for g in lates:
                d = np.mean(acc[g], 0); mdel[(g, r)] = d / np.linalg.norm(d)
            g0 = cfg["rank_frac"]
            svb[r] = np.linalg.svd(np.stack(acc[g0]), full_matrices=False)[2]  # rows = right singular vectors (uncentred)
        H = len(next(iter(mdel.values())))
        rnd = {(g, j): (lambda x: x / np.linalg.norm(x))(rng.standard_normal(H)) for g in lates for j in range(cfg["n_rand"])}
        rndk = {(k, j): np.linalg.qr(rng.standard_normal((H, k)))[0].T for k in cfg["ranks"] for j in range(cfg["n_rand"])}
        geo = {str(g): dict(fams=fams, cos=[[float(mdel[(g, a_)] @ mdel[(g, b_)]) for b_ in fams] for a_ in fams]) for g in lates}

        Wu = model.get_output_embeddings().weight.float()
        gain = model.model.norm.weight.float()
        V = Wu.shape[0]

        def udir(ids):
            B = (Wu[ids] * gain).double().cpu().numpy()
            return np.linalg.qr(B.T)[0].T  # orthonormal rows spanning the gain-scaled unembedding rows

        rows = []
        for p in vp:
            T = p["key"].split("/")[1]
            pr = (p["a_c"], p["a_f"])
            mg = lambda lp: float(lp[pr[0]] - lp[pr[1]])  # noqa: E731
            Mc, Mf = mg(run_lp(p["ic"], [])), mg(run_lp(p["if_"], []))
            q = p["item"].split("||")[1].replace(" So ", "").rstrip(" =").split(" ")
            row = dict(target=T, Mc=Mc, Mf=Mf, used=Mc - Mf >= cfg["min_gap"], item=p.get("item"), first=_first(p, tok, q[0], q[2]))
            if not row["used"]:
                rows.append(row); continue
            E = lambda M: (M - Mf) / (Mc - Mf)  # noqa: E731
            base, pat, (P, v) = deltas(p, T, T)
            pa = (lc, add_at(P, v))
            row["patch"] = E(mg(run_lp(p["if_"], [pa])))
            other = cfg["ref_position"] if T in SIZE else cfg["ref_size"]
            for g, l in lates.items():
                d = (pat[l][-1] - base[l][-1]).double().cpu().numpy()
                row[f"dnorm:{g}"] = float(np.linalg.norm(d) / (np.linalg.norm(base[l][-1].double().cpu().numpy()) + 1e-12))
                row[f"dcos:{g}"] = float(d @ mdel[(g, T)] / (np.linalg.norm(d) + 1e-12))
                row[f"rf:{g}"] = E(mg(run_lp(p["if_"], [pa, (l, restore(base[l], "final"))])))
                row[f"rnf:{g}"] = E(mg(run_lp(p["if_"], [pa, (l, restore(base[l], "nonfinal"))])))
                row[f"pd:{g}"] = E(mg(run_lp(p["if_"], [pa, (l, proj_out(mdel[(g, T)]))])))
                row[f"pdx:{g}"] = E(mg(run_lp(p["if_"], [pa, (l, proj_out(mdel[(g, other)]))])))
                ud = (Wu[pr[0]] - Wu[pr[1]]) * gain
                ud = (ud / ud.norm()).double().cpu().numpy()
                row[f"ucos:{g}"] = float(d @ ud / (np.linalg.norm(d) + 1e-12))
                row[f"pu:{g}"] = E(mg(run_lp(p["if_"], [pa, (l, proj_out(ud))])))
                row[f"pu2:{g}"] = E(mg(run_lp(p["if_"], [pa, (l, proj_outk(udir(list(pr))))])))
                for j in range(cfg["n_rand"]):
                    t1, t2 = (int(x) for x in rng.integers(0, V, 2))
                    rd = ((Wu[t1] - Wu[t2]) * gain); rd = (rd / rd.norm()).double().cpu().numpy()
                    row[f"purand:{g}_{j}"] = E(mg(run_lp(p["if_"], [pa, (l, proj_out(rd))])))
                for j in range(cfg["n_rand"]):
                    row[f"prand:{g}_{j}"] = E(mg(run_lp(p["if_"], [pa, (l, proj_out(rnd[(g, j)]))])))
            lk = lates[cfg["rank_frac"]]
            for k in cfg["ranks"]:
                B = svb[T][: min(k, len(svb[T]))]
                row[f"pk:{k}"] = E(mg(run_lp(p["if_"], [pa, (lk, proj_outk(B))])))
                for j in range(cfg["n_rand"]):
                    row[f"pkrand:{k}_{j}"] = E(mg(run_lp(p["if_"], [pa, (lk, proj_outk(rndk[(k, j)]))])))
            rows.append(row)
        log(f"[ss2] {m} done ({time.time() - t0:.0f}s); layers code {lc} late {lates}")
        dump(dict(model=m, rows=rows, geo=geo, late_layers={str(g): l for g, l in lates.items()}), path)
        del model
    log("[ss2] done")


if __name__ == "__main__":
    main()
