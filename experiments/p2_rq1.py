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
import json
import os
import re
import time
from collections import Counter, defaultdict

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


# Independent stimuli (data/indep_rq1, separate author from the frozen spec): set -> lab rule name, so that the
# frozen scorer applies unchanged. T_pos mixes names and two-digit numbers; it stands in for fs2 (no nm_first).
INDEP_MAP = dict(S1_size="maxmin", S2_size="ex_mm", S3_size="cx_size", S1_pos="firstsec", S2_pos="ex_fs",
                 S3_pos="cx_pos", T_num2="mm2", T_stated="nm_more", T_known="an_big", T_pos="fs2", T_tie="nm_ftie")


def first_hi_indep(x):
    """+1 if the first candidate is the larger one, -1 if smaller, 0 if tied; None if unknown."""
    if x["larger"] is not None:
        return 1 if x["first"] == x["larger"] else -1
    m = re.match(r"(\w+) has (\d+) \w+ and (\w+) has (\d+)", x["context"])
    if m:
        return int(np.sign(int(m.group(2)) - int(m.group(4))))
    m = re.search(r"(\d+)\D+?(\d+)\D*$", x["query"])
    return int(np.sign(int(m.group(1)) - int(m.group(2)))) if m else None


def first_hi_lab(T, item):
    try:
        from experiments.p2_rf2_score import first_higher
        return first_higher(T, item)
    except Exception:
        return None


def svd_vt(A):
    """Right singular vectors. LAPACK gesdd (numpy default) can fail to converge on finite, well-conditioned
    matrices (seen 2026-12-15: Falcon3-1B, depth 0.85, mm2 on macOS); fall back to gesvd, same decomposition."""
    try:
        return np.linalg.svd(A, full_matrices=False)[2]
    except np.linalg.LinAlgError:
        import scipy.linalg
        return scipy.linalg.svd(A, full_matrices=False, lapack_driver="gesvd")[2]


def pair_from(tok, c_rule, c_q, c_ans, f_rule, f_q, f_ans):
    """Token-aligned twin pair (same checks as p2_stitch.build_pairs)."""
    from experiments.p2_rule_locus import answer_split
    sp = answer_split(tok, c_ans, f_ans)
    if sp is None:
        return None
    pre, a_c, a_f = sp
    rc, rf = models.encode(tok, c_rule), models.encode(tok, f_rule)
    ic, if_ = models.encode(tok, c_rule + c_q) + pre, models.encode(tok, f_rule + f_q) + pre
    if len(ic) != len(if_) or len(rc) != len(rf) or ic[:len(rc)] != rc or if_[:len(rf)] != rf:
        return None
    dif = [t for t in range(len(ic)) if ic[t] != if_[t]]
    if not dif or max(dif) >= len(rc):
        return None
    nr = len(rc)
    rest = [t for t in range(dif[0] + 1, nr) if t not in dif]
    return dict(ic=ic, if_=if_, a_c=a_c, a_f=a_f, rest=rest, after=rest + list(range(nr, len(ic))), diff=dif)


def indep_pairs(cfg, tok, split, names, maxn):
    inv = {v: k for k, v in INDEP_MAP.items()}
    sets = {inv[n] for n in names if n in inv}
    by = defaultdict(dict)
    for line in open(os.path.join(ROOT, cfg["indep_path"])):
        x = json.loads(line)
        if x["split"] == split and x["set"] in sets:
            by[(x["set"], x["id"])][x["flipped"]] = x
    out, k = [], Counter()
    for (st, _), tw in sorted(by.items()):
        name = INDEP_MAP[st]
        if k[name] >= maxn or len(tw) != 2:
            continue
        c, f = tw[False], tw[True]
        d = pair_from(tok, c["context"], c["query"], c["answer"], f["context"], f["query"], f["answer"])
        if d is None:
            continue
        d.update(key=f"operator/{name}", item=c["context"] + "||" + c["query"], fam="operator",
                 clean_first=c["answer"] == c["first"], first_hi=first_hi_indep(c))
        out.append(d); k[name] += 1
    return out


def indep_neutral(cfg, split):
    out = []
    for line in open(os.path.join(ROOT, cfg["indep_path"])):
        x = json.loads(line)
        if x["set"] == "T_neutral" and x["split"] == split and not x["flipped"]:
            out.append(dict(src="T_neutral", text=x["context"] + x["query"], larger=x["answer"], smaller=x["alt"],
                            first_larger=x["first"] == x["answer"]))
    return out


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
        if cfg.get("stimuli") == "indep":
            tp = indep_pairs(cfg, tok, "train", allr, cfg["max_train_pairs_per_rule"])
            vp = indep_pairs(cfg, tok, cfg["eval_split"], cfg["targets"], cfg["max_pairs_per_rule"])
        else:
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
                sub[(f, r)] = svd_vt(D.reshape(-1, D.shape[-1]))[: cfg["rank"]]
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
                       clean_first=p["clean_first"] if "clean_first" in p else clean_first(p, tok), item=p.get("item"),
                       first_hi=p["first_hi"] if "first_hi" in p else first_hi_lab(T, p.get("item") or ""))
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
        for it in (indep_neutral(cfg, cfg["eval_split"]) if cfg.get("stimuli") == "indep"
                   else neutral_items(cfg, cfg["eval_split"])):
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
