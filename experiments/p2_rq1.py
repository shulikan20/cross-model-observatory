"""RQ1 (D-044; docs/rq1_design.md; FINDINGS pre-registration "RQ1"): computed criterion vs injected concept.

Codes (mean clean - flipped train-twin difference at the query positions, as in CC-1) from three source kinds:
  S1 stated rule (maxmin, firstsec), S2 example-induced rule with no criterion word (ex_mm, ex_fs),
  S3 concept contrast before a neutral rule (cx_size, cx_pos); S4 controls (opswap, random, sham).
Blocks per model, on competent target pairs (Mc - Mf >= min_gap):
  dose         add alpha * code, norm-matched to the target's own code, at the flipped twin's last k positions;
               E = (M - Mf) / (Mc - Mf).
  interchange  on the CLEAN twin, set the component along the source's unit code direction (rank 1 per position)
               or inside its rank-r train-difference subspace to the FLIPPED twin's value; flip fraction
               X = (Mx - Mc) / (Mf - Mc). On-distribution: nothing is added that the flipped run did not contain.
  neutral      rule 'a S b means one of a and b'; D = logp(larger) - logp(smaller); report D(alpha) - D(sham).
  geometry     cosines between all codes at each depth.
Source competence (S2): the source rule's own val pairs, per operand order, recorded as rows of target = source.
"""
import argparse
import os
import time
from collections import Counter

import numpy as np
import torch
import yaml

from experiments.p2_cc1 import neutral_items
from experiments.p2_code_generalise import qpos
from experiments.p2_rule_locus import last_logprobs, replace_states
from experiments.p2_stitch import all_states, build_pairs, layer_for
from lab import models
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def clean_first(p, tok):
    """Operand order of a twin pair: True if the clean answer is the first operand of the query (' So x S y =').
    For size rules this is 'larger first'; for position rules it is always True."""
    q = tok.decode(p["ic"]).split(" So ")[-1].split(" =")[0].split(" ")
    return q[0].startswith(tok.decode([p["a_c"]]).strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_rq1.yaml")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    srcs = cfg["sources"]
    allr = sorted(set(srcs) | set(cfg["targets"]))
    tcfg = dict(cfg, splits=["train"], rules=[f"operator/{r}" for r in allr], max_pairs_per_rule=cfg["max_train_pairs_per_rule"])
    vcfg = dict(cfg, splits=[cfg["eval_split"]], rules=[f"operator/{r}" for r in cfg["targets"]],
                max_pairs_per_rule=cfg["max_pairs_per_rule"])
    for m in cfg["models"]:
        path = os.path.join(run, f"{m}.json")
        if os.path.exists(path):
            continue
        rng = np.random.default_rng(cfg["seed"])
        t0 = time.time()
        model, tok = models.load(m); dev = next(model.parameters()).device; L = models.n_layers(model)
        tp, vp = build_pairs(tcfg, tok), build_pairs(vcfg, tok)
        log(f"[rq1] {m}: train pairs {dict(Counter(p['key'] for p in tp))}; eval pairs {dict(Counter(p['key'] for p in vp))}")
        lays = {f: layer_for(L, f) for f in cfg["fracs"]}
        ls = sorted(set(lays.values()))
        TC = all_states(model, tok, [p["ic"] for p in tp], ls)
        TF = all_states(model, tok, [p["if_"] for p in tp], ls)
        code, sub = {}, {}
        for f, l in lays.items():
            for r in allr:
                idx = [i for i, p in enumerate(tp) if p["key"] == f"operator/{r}"]
                if not idx:
                    continue
                n = Counter(len(qpos(tp[i])) for i in idx).most_common(1)[0][0]
                idx = [i for i in idx if len(qpos(tp[i])) == n]
                D = np.stack([(TC[i][l] - TF[i][l])[qpos(tp[i])] for i in idx]).astype(np.float64)
                code[(f, r)] = D.mean(0)
                sub[(f, r)] = np.linalg.svd(D.reshape(-1, D.shape[-1]), full_matrices=False)[2][: cfg["rank"]]
        del TC, TF
        geo = {}
        for f in lays:
            for s in allr:
                for t in allr:
                    if (f, s) in code and (f, t) in code:
                        k = min(len(code[(f, s)]), len(code[(f, t)]))
                        x, y = code[(f, s)][-k:].ravel(), code[(f, t)][-k:].ravel()
                        geo[f"{f}|{s}|{t}"] = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))

        def lp_at(ids, layer=None, P=None, vecs=None):
            x = torch.tensor([ids], device=dev)
            if layer is None:
                return last_logprobs(model, x)[0]
            Tn = len(ids); mask = torch.zeros(1, Tn, dtype=torch.bool); mask[0, P] = True
            new = torch.zeros(1, Tn, vecs.shape[1]); new[0, P] = torch.tensor(vecs, dtype=torch.float32)
            with replace_states(model, layer, mask.to(dev), new.to(dev)):
                return last_logprobs(model, x)[0]

        def fit_rows(v, k):
            v = v[-min(len(v), k):]
            return np.vstack([np.zeros((k - len(v), v.shape[1])), v]) if len(v) < k else v

        f = cfg["frac"]; l = lays[f]
        rows = []
        for p in vp:
            T = p["key"].split("/")[1]
            pr = (p["a_c"], p["a_f"])
            mg = lambda lp: float(lp[pr[0]] - lp[pr[1]])  # noqa: E731
            Mc, Mf = mg(lp_at(p["ic"])), mg(lp_at(p["if_"]))
            row = dict(target=T, Mc=Mc, Mf=Mf, used=Mc - Mf >= cfg["min_gap"], clean_ok=Mc > 0, flip_ok=Mf < 0,
                       clean_first=clean_first(p, tok), item=p.get("item"))
            if not row["used"] or T in cfg.get("competence_only", []):
                rows.append(row); continue
            S = all_states(model, tok, [p["if_"], p["ic"]], [l])
            k0 = len(qpos(p))
            own = code[(f, T)]
            k = min(len(own), k0)
            P = list(range(len(p["if_"]) - k, len(p["if_"])))
            tn = np.linalg.norm(own[-k:])
            E = lambda M: (M - Mf) / (Mc - Mf)  # noqa: E731
            X = lambda M: (M - Mc) / (Mf - Mc)  # noqa: E731
            fb, cb = S[0][l][P].astype(np.float64), S[1][l][P].astype(np.float64)
            row["sham"] = E(mg(lp_at(p["if_"], l, P, fb)))
            vecs, dirs = {}, {}
            for s in srcs + [T]:
                v = fit_rows(code[(f, s)], k)
                nm = "own" if s == T else s
                vecs[nm] = v * (tn / (np.linalg.norm(v) + 1e-12))
                dirs[nm] = (v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12), sub[(f, s)])
            for j in range(cfg["n_rand"]):
                u = rng.standard_normal(own[-k:].shape)
                vecs[f"rand{j}"] = u / np.linalg.norm(u, axis=1, keepdims=True) * np.linalg.norm(own[-k:], axis=1, keepdims=True)
                dirs[f"rand{j}"] = (u / np.linalg.norm(u, axis=1, keepdims=True),
                                    np.linalg.qr(rng.standard_normal((cb.shape[1], cfg["rank"])))[0].T)
            for nm, v in vecs.items():
                for al in cfg["alphas"]:
                    row[f"dose:{nm}|{al:g}"] = E(mg(lp_at(p["if_"], l, P, fb + al * v)))
            for nm, (u, B) in dirs.items():
                x1 = cb + np.sum((fb - cb) * u, 1, keepdims=True) * u
                row[f"x1:{nm}"] = X(mg(lp_at(p["ic"], l, P, x1)))
                xk = cb + ((fb - cb) @ B.T) @ B
                row[f"xk:{nm}"] = X(mg(lp_at(p["ic"], l, P, xk)))
            row["x_full"] = X(mg(lp_at(p["ic"], l, P, fb)))  # all directions at these positions (ceiling)
            rows.append(row)
        log(f"[rq1] {m} dose+interchange done ({time.time() - t0:.0f}s)")
        nrows = []
        cnt = Counter()
        for it in neutral_items(cfg, cfg["eval_split"]):
            if cnt[it["src"]] >= cfg["max_neutral_per_src"]:
                continue
            from experiments.p2_rule_locus import answer_split
            sp = answer_split(tok, it["larger"], it["smaller"])
            if sp is None:
                continue
            pre, aL, aS = sp
            ids = models.encode(tok, it["text"]) + pre
            cnt[it["src"]] += 1
            D0 = lambda lp: float(lp[aL] - lp[aS])  # noqa: E731
            row = dict(src=it["src"], first_larger=it["first_larger"], D=D0(lp_at(ids)))
            S = all_states(model, tok, [ids], [l])[0]
            ref = code[(f, cfg["neutral_norm_ref"])]
            for s in cfg["neutral_sources"] + [f"rand{j}" for j in range(cfg["n_rand"])]:
                if s.startswith("rand"):
                    u = np.random.default_rng(cfg["seed"] + int(s[4:])).standard_normal(ref.shape)
                    v = u / np.linalg.norm(u, axis=1, keepdims=True) * np.linalg.norm(ref, axis=1, keepdims=True)
                else:
                    v = code[(f, s)]
                    v = v * (np.linalg.norm(ref[-len(v):]) / (np.linalg.norm(v) + 1e-12))  # norm-matched to ref
                kk = len(v)
                P = list(range(len(ids) - kk, len(ids)))
                base = S[l][P].astype(np.float64)
                row.setdefault("sham", D0(lp_at(ids, l, P, base)))
                for al in cfg["neutral_alphas"]:
                    row[f"{s}|{al:g}"] = D0(lp_at(ids, l, P, base + al * v))
            nrows.append(row)
        log(f"[rq1] {m} done ({time.time() - t0:.0f}s); neutral items {dict(cnt)}")
        dump(dict(model=m, rows=rows, neutral=nrows, geo=geo, layer=l, n_layers=L), path)
        del model
    log("[rq1] done")


if __name__ == "__main__":
    main()
