"""CC-1: competence-controlled causal comparison of rule codes (docs/cc1_design.md; FINDINGS pre-registration).

Three blocks per model, codes as in p2_code_roleswap (mean clean - flipped train-twin difference at the
qpos positions, aligned from the end):
  dose      add alpha * code (norm-matched to the target's own code) at the flipped twin's code positions;
            E = (M - Mf) / (Mc - Mf). Sources: own, cfg sources, rand (n seeds). Sham = alpha 0 (same hook).
  ablate    on the CLEAN twin: project out (a) the source code row per position (rank 1) or (b) the top-k PCA
            subspace of the source's per-item, per-position train differences; random rank-matched controls;
            'mid' = replace with the target rule's train clean/flipped midpoint (removes the whole contrast).
            Readout E_abl = (Ma - Mf) / (Mc - Mf): 1 = intact, 0 = as if flipped.
  neutral   rule 'a S b means one of a and b' (selection undetermined), contexts from val size-rule items;
            D = logp(larger) - logp(smaller) first differing token; add raw alpha * code at the last k positions;
            report D(alpha) - D(sham). Position effect = the same delta signed by operand order.
"""
import argparse
import os
import time
from collections import Counter

import numpy as np
import torch
import yaml

from experiments.p2_code_generalise import qpos
from experiments.p2_rule_locus import answer_split, last_logprobs, replace_states
from experiments.p2_stitch import all_states, build_pairs, layer_for
from lab import models
from lab.data.rules import all_items
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def neutral_items(cfg, split):
    out = []
    for it in all_items(cfg["seed"], order=True):
        if it["family"] != "operator" or it["rule"] not in cfg["neutral_from"] or it["flipped"] or it["split"] != split:
            continue
        pre, rest = it["rule_text"].split("In Zeta notation, ")
        sym = rest.split(" ")[1]
        first = it["query"].split(" ")[2]
        out.append(dict(src=it["rule"], text=pre + f"In Zeta notation, a {sym} b means one of a and b." + it["query"],
                        larger=it["answer"], smaller=it["alt"], first_larger=(first == it["answer"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_cc1.yaml")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    allr = sorted(set(cfg["sources"]) | set(cfg["targets"]) | set(cfg["ablate"]))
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
        lays = {f: layer_for(L, f) for f in cfg["fracs"]}
        ls = sorted(set(lays.values()))
        TC = all_states(model, tok, [p["ic"] for p in tp], ls)
        TF = all_states(model, tok, [p["if_"] for p in tp], ls)
        code, mid, sub = {}, {}, {}
        for f, l in lays.items():
            for r in allr:
                idx = [i for i, p in enumerate(tp) if p["key"] == f"operator/{r}"]
                if not idx:
                    continue
                n = Counter(len(qpos(tp[i])) for i in idx).most_common(1)[0][0]
                idx = [i for i in idx if len(qpos(tp[i])) == n]
                D = np.stack([(TC[i][l] - TF[i][l])[qpos(tp[i])] for i in idx]).astype(np.float64)  # [N, n, d]
                code[(f, r)] = D.mean(0)
                mid[(f, r)] = np.mean([(TC[i][l] + TF[i][l])[qpos(tp[i])] / 2 for i in idx], 0).astype(np.float64)
                X = D.reshape(-1, D.shape[-1])
                sub[(f, r)] = np.linalg.svd(X, full_matrices=False)[2][: cfg["rank"]]  # uncentred: code direction included
        del TC, TF
        geo = {}
        for f in lays:
            for s in allr:
                for t in allr:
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

        rows = []
        for p in vp:
            T = p["key"].split("/")[1]
            pr = (p["a_c"], p["a_f"])
            mg = lambda lp: float(lp[pr[0]] - lp[pr[1]])  # noqa: E731
            Mc, Mf = mg(lp_at(p["ic"])), mg(lp_at(p["if_"]))
            row = dict(target=T, Mc=Mc, Mf=Mf, used=Mc - Mf >= cfg["min_gap"], clean_ok=Mc > 0, flip_ok=Mf < 0,
                       item=p.get("item"))
            if not row["used"]:
                rows.append(row); continue
            S = all_states(model, tok, [p["if_"], p["ic"]], ls)
            k0 = len(qpos(p))
            E = lambda M: (M - Mf) / (Mc - Mf)  # noqa: E731
            for f, l in lays.items():
                own = code[(f, T)]
                k = min(len(own), k0)
                P = list(range(len(p["if_"]) - k, len(p["if_"])))
                tn = np.linalg.norm(own[-k:])
                # --- dose (flipped twin) ---
                if f in cfg["dose_fracs"]:
                    base = S[0][l][P].astype(np.float64)
                    row[f"sham|{f}"] = E(mg(lp_at(p["if_"], l, P, base)))
                    vecs = {}
                    for s in cfg["sources"] + [T]:
                        v = fit_rows(code[(f, s)], k)
                        vecs["own" if s == T else s] = v * (tn / (np.linalg.norm(v) + 1e-12))
                    for j in range(cfg["n_rand"]):
                        u = rng.standard_normal(own[-k:].shape)
                        vecs[f"rand{j}"] = u / np.linalg.norm(u, axis=1, keepdims=True) * np.linalg.norm(own[-k:], axis=1, keepdims=True)
                    for nm, v in vecs.items():
                        for al in cfg["alphas"]:
                            row[f"{nm}|{f}|{al:g}"] = E(mg(lp_at(p["if_"], l, P, base + al * v)))
                # --- ablation (clean twin) ---
                cb = S[1][l][P].astype(np.float64)
                for s in cfg["ablate"] + [T]:
                    nm = "own" if s == T else s
                    c = fit_rows(code[(f, s)], k)
                    u = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-12)
                    row[f"abl1:{nm}|{f}"] = E(mg(lp_at(p["ic"], l, P, cb - np.sum(cb * u, 1, keepdims=True) * u)))
                    B = sub[(f, s)]
                    row[f"ablk:{nm}|{f}"] = E(mg(lp_at(p["ic"], l, P, cb - (cb @ B.T) @ B)))
                for j in range(cfg["n_rand_abl"]):
                    u = rng.standard_normal(cb.shape); u /= np.linalg.norm(u, axis=1, keepdims=True)
                    row[f"abl1:rand{j}|{f}"] = E(mg(lp_at(p["ic"], l, P, cb - np.sum(cb * u, 1, keepdims=True) * u)))
                    B = np.linalg.qr(rng.standard_normal((cb.shape[1], cfg["rank"])))[0].T
                    row[f"ablk:rand{j}|{f}"] = E(mg(lp_at(p["ic"], l, P, cb - (cb @ B.T) @ B)))
                row[f"mid|{f}"] = E(mg(lp_at(p["ic"], l, P, fit_rows(mid[(f, T)], k))))
            rows.append(row)
        log(f"[cc1] {m} dose+ablation done ({time.time() - t0:.0f}s)")
        # --- neutral rule ---
        nrows = []
        cnt = Counter()
        for it in neutral_items(cfg, cfg["eval_split"]):
            if cnt[it["src"]] >= cfg["max_neutral_per_src"]:
                continue
            sp = answer_split(tok, it["larger"], it["smaller"])
            if sp is None:
                continue
            pre, aL, aS = sp
            ids = models.encode(tok, it["text"]) + pre
            cnt[it["src"]] += 1
            D0 = lambda lp: float(lp[aL] - lp[aS])  # noqa: E731
            row = dict(src=it["src"], first_larger=it["first_larger"], D=D0(lp_at(ids)))
            S = all_states(model, tok, [ids], ls)[0]
            for f, l in lays.items():
                if f not in cfg["dose_fracs"]:
                    continue
                for s in cfg["neutral_sources"]:
                    v = code[(f, s)]; k = len(v)
                    P = list(range(len(ids) - k, len(ids)))
                    base = S[l][P].astype(np.float64)
                    row.setdefault(f"sham|{f}", D0(lp_at(ids, l, P, base)))
                    for al in cfg["neutral_alphas"]:
                        row[f"{s}|{f}|{al:g}"] = D0(lp_at(ids, l, P, base + al * v))
                    if s == cfg["neutral_sources"][0]:
                        for j in range(cfg["n_rand"]):
                            u = rng.standard_normal(v.shape)
                            u = u / np.linalg.norm(u, axis=1, keepdims=True) * np.linalg.norm(v, axis=1, keepdims=True)
                            for al in cfg["neutral_alphas"]:
                                row[f"rand{j}|{f}|{al:g}"] = D0(lp_at(ids, l, P, base + al * u))
            nrows.append(row)
        log(f"[cc1] {m} done ({time.time() - t0:.0f}s); neutral items {dict(cnt)}")
        dump(dict(model=m, rows=rows, neutral=nrows, geo=geo), path)
        del model
    log("[cc1] done")


if __name__ == "__main__":
    main()
