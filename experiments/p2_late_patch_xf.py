"""H-037 across model families (Qwen-1.5B, SmolLM2-1.7B, OLMo-2-1B; FINDINGS 2026-12-13 expectations).
Same design as p2_late_patch (difference-fitted map D_out, conditions own / diff_out / other / rand), but A and B
have different tokenizers: twins are matched by item (rule text + query) and the query positions (after the rule
text, through the answer prefix) are aligned from the END; an item is used for (A, B) only if both models give the
same number of query positions. Map fits use train twins of other rules matched the same way. No whole-state map.

    python3 -m experiments.p2_late_patch_xf --config configs/p2_late_patch_xf.yaml
"""
import argparse
import os
import time

import numpy as np
import torch
import yaml

from experiments.p2_late_diag import fit_lin0
from experiments.p2_rule_locus import last_logprobs, replace_states
from experiments.p2_stitch import all_states, build_pairs, layer_for
from lab import models
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
qpos = lambda p: list(range(len(p["ic"]) - len(p["after"]) + len(p["rest"]), len(p["ic"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_late_patch_xf.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    ms = cfg["models"]
    tcfg = dict(cfg, splits=["train"], rules=cfg["fit_rules"], max_pairs_per_rule=cfg["max_train_pairs_per_rule"])
    S, Ls, P, TP = {}, {}, {}, {}
    for m in ms:
        t0 = time.time()
        model, tok = models.load(m); L = models.n_layers(model); Ls[m] = L
        P[m] = {p["item"]: p for p in build_pairs(cfg, tok)}
        TP[m] = {p["item"]: p for p in build_pairs(tcfg, tok)}
        lay = [layer_for(L, f) for f in cfg["fracs"]]
        vi, ti = list(P[m]), list(TP[m])
        st = lambda items, d, k: dict(zip(items, all_states(model, tok, [d[i][k] for i in items], lay)))
        S[m] = dict(clean=st(vi, P[m], "ic"), flip=st(vi, P[m], "if_"), tclean=st(ti, TP[m], "ic"), tflip=st(ti, TP[m], "if_"))
        log(f"[xf] {m}: val twins {len(vi)}, train twins {len(ti)}, {time.time() - t0:.0f}s")
        del model
    rng = np.random.default_rng(cfg["seed"])
    for B in cfg.get("recipients", ms):  # 2026-12-16: random-init donors are never recipients
        path = os.path.join(run, f"B_{B}.json")
        if os.path.exists(path):
            continue
        model, tok = models.load(B); dev = next(model.parameters()).device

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
        rows = []
        for f in cfg["fracs"]:
            lb = layer_for(Ls[B], f)
            for A in ms:
                if A == B:
                    continue
                la = layer_for(Ls[A], f)
                same = lambda pa, pb: len(qpos(pa)) == len(qpos(pb))
                for key in sorted({p["key"] for p in P[B].values()}):
                    tr = [i for i in TP[B] if i in TP[A] and TP[B][i]["key"] != key and same(TP[A][i], TP[B][i])]
                    dA = np.concatenate([(S[A]["tclean"][i][la] - S[A]["tflip"][i][la])[qpos(TP[A][i])] for i in tr])
                    dB = np.concatenate([(S[B]["tclean"][i][lb] - S[B]["tflip"][i][lb])[qpos(TP[B][i])] for i in tr])
                    D = fit_lin0(dA, dB, cfg["ridge"])
                    Din = mean_in = None
                    if cfg.get("in_type"):  # 2026-12-14 (A-cov): map fit INCLUDING this rule's train twins + B-only rule vector
                        tri = [i for i in TP[B] if i in TP[A] and same(TP[A][i], TP[B][i])]
                        Din = fit_lin0(np.concatenate([(S[A]["tclean"][i][la] - S[A]["tflip"][i][la])[qpos(TP[A][i])] for i in tri]),
                                       np.concatenate([(S[B]["tclean"][i][lb] - S[B]["tflip"][i][lb])[qpos(TP[B][i])] for i in tri]),
                                       cfg["ridge"])
                        own_tr = [i for i in TP[B] if TP[B][i]["key"] == key]
                        mean_in = {}  # per number of query positions: B's mean own train difference for this rule
                        for i in own_tr:
                            mean_in.setdefault(len(qpos(TP[B][i])), []).append((S[B]["tclean"][i][lb] - S[B]["tflip"][i][lb])[qpos(TP[B][i])])
                        mean_in = {k: np.mean(v, axis=0).astype(np.float64) for k, v in mean_in.items()}
                    test = [i for i in P[B] if i in P[A] and P[B][i]["key"] == key and same(P[A][i], P[B][i])]
                    others = [i for i in P[A] if P[A][i]["key"] != key]
                    for i in test:
                        p, pa = P[B][i], P[A][i]
                        pr = (p["a_c"], p["a_f"])
                        Mc, Mf = margin(p["ic"], pr), margin(p["if_"], pr)
                        row = dict(f=f, A=A, B=B, key=key, item=i, Mc=Mc, Mf=Mf, n_fit=len(tr))
                        if Mc - Mf < cfg["min_gap"]:
                            row["used"] = False; rows.append(row); continue
                        row["used"] = True
                        Q = qpos(p)
                        base = S[B]["flip"][i][lb][Q].astype(np.float64)
                        delta = {"own": (S[B]["clean"][i][lb] - S[B]["flip"][i][lb])[Q].astype(np.float64),
                                 "diff_out": D((S[A]["clean"][i][la] - S[A]["flip"][i][la])[qpos(pa)])}
                        oth = [j for j in others if len(qpos(P[A][j])) == len(Q)]
                        if oth:
                            j = oth[int(rng.integers(len(oth)))]
                            delta["other"] = D((S[A]["clean"][j][la] - S[A]["flip"][j][la])[qpos(P[A][j])])
                            if Din is not None:
                                delta["other_in"] = Din((S[A]["clean"][j][la] - S[A]["flip"][j][la])[qpos(P[A][j])])
                                row["other_key"] = P[A][j]["key"]
                        if Din is not None:
                            delta["diff_in"] = Din((S[A]["clean"][i][la] - S[A]["flip"][i][la])[qpos(pa)])
                            if len(Q) in mean_in:
                                delta["mean_in"] = mean_in[len(Q)]
                        u = rng.standard_normal(base.shape); u /= np.linalg.norm(u, axis=1, keepdims=True)
                        delta["rand"] = u * np.linalg.norm(delta["diff_out"], axis=1, keepdims=True)
                        for nm, dl in delta.items():
                            for al in cfg["alphas"]:
                                if nm == "own" and al != 1:
                                    continue
                                row[f"{nm}|{al:g}"] = (margin(p["if_"], pr, lb, Q, base + al * dl) - Mf) / (Mc - Mf)
                        rows.append(row)
                log(f"[xf] B={B} f={f} A={A} done ({sum(r.get('used', False) for r in rows if r['A'] == A and r['f'] == f)} used)")
        dump(dict(B=B, rows=rows), path)
        del model
    log("[xf] done")


if __name__ == "__main__":
    main()
