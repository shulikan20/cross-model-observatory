"""Block A follow-up of the late-state diagnosis (FINDINGS 2026-12-13, D3 met): does the late rule-dependent
difference, mapped by a map fit on OTHER rules' twin differences, make B follow A's rule?

On B's FLIPPED prompt, at layer round(f*L) and the query positions (after the rule text), B's states are set to
    B_flip + alpha * delta
and E = (M_patched - M_flip) / (M_clean - M_flip): 1 = B now answers as under the clean rule (transfer), 0 = no effect.
delta per condition:
  own        B's own difference B_clean - B_flip (ceiling; alpha 1 = B's clean states at those positions)
  diff_out   D_out(A_clean - A_flip): linear map fit on query-position differences of TRAIN twins of other rules
  ridge      M(A_clean) - M(A_flip): whole-state ridge map (as stitched; corpus + same-format prompts)
  other      D_out applied to A's difference from a val twin of a DIFFERENT operator rule (rule specificity)
  rand       random direction per position with |diff_out delta|'s norm (damage control)
Self-family only (Qwen 0.5B/1.5B/3B, shared tokenizer). A != B. Tested rule held out of every map fit.

    python3 -m experiments.p2_late_patch --config configs/p2_late_patch.yaml
"""
import argparse
import os
import time

import numpy as np
import torch
import yaml

from experiments.p2_late_diag import fit_lin0
from experiments.p2_rule_locus import last_logprobs, replace_states
from experiments.p2_rule_transplant import corpus_texts
from experiments.p2_stitch import all_states, arith_texts, build_pairs, fit_map, layer_for
from lab import models
from lab.data.rules import all_items
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_late_patch.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    ms = cfg["models"]
    tcfg = dict(cfg, splits=["train"], rules=cfg["fit_rules"], max_pairs_per_rule=cfg["max_train_pairs_per_rule"])
    S, Ls = {}, {}
    pairs = tpairs = None
    for m in ms:
        t0 = time.time()
        model, tok = models.load(m); L = models.n_layers(model); Ls[m] = L
        if pairs is None:
            pairs = build_pairs(cfg, tok); tpairs = build_pairs(tcfg, tok)
            ct = corpus_texts() + arith_texts(cfg["seed"])
            seen = set()
            for i in all_items(cfg["seed"]):
                t = i["rule_text"] + i["query"]
                if i["split"] == "train" and t not in seen:
                    seen.add(t); ct.append((t, f"{i['family']}/{i['rule']}"))
            corpus_ids = [models.encode(tok, t) for t, _ in ct]; corpus_key = [k for _, k in ct]
            log(f"[lpatch] val twins {len(pairs)}, train twins {len(tpairs)}")
        layers = sorted({layer_for(L, f) for f in cfg["fracs"]})
        S[m] = dict(corpus=all_states(model, tok, corpus_ids, layers),
                    clean=all_states(model, tok, [p["ic"] for p in pairs], layers),
                    flip=all_states(model, tok, [p["if_"] for p in pairs], layers),
                    tclean=all_states(model, tok, [p["ic"] for p in tpairs], layers),
                    tflip=all_states(model, tok, [p["if_"] for p in tpairs], layers))
        del model
        log(f"[lpatch] states {m} {time.time() - t0:.0f}s")
    POS = cfg.get("positions", "query")  # 2026-12-13: "from_diff" = first differing rule token .. end (mid-depth test)
    if POS == "query":
        qpos = lambda p: list(range(len(p["ic"]) - len(p["after"]) + len(p["rest"]), len(p["ic"])))
    else:
        qpos = lambda p: list(range(p["diff"][0], len(p["ic"])))
    keys = sorted({p["key"] for p in pairs})
    if cfg.get("patch_rules"):  # 2026-12-13 (H-039): patch only these; other val rules serve as the "other" pool
        keys = [k for k in keys if k in cfg["patch_rules"]]
    rng = np.random.default_rng(cfg["seed"])
    for B in ms:
        path = os.path.join(run, f"B_{B}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(B); dev = next(model.parameters()).device

        def margin(ids, pr, layer=None, P=None, vecs=None):
            x = torch.tensor([ids], device=dev)
            if layer is None:
                lp = last_logprobs(model, x)[0]
            else:
                T = len(ids); mask = torch.zeros(1, T, dtype=torch.bool); mask[0, P] = True
                new = torch.zeros(1, T, vecs.shape[1]); new[0, P] = torch.tensor(vecs, dtype=torch.float32)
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
                for key in keys:
                    keep = [i for i, k in enumerate(corpus_key) if k != key]
                    XA = np.concatenate([S[A]["corpus"][i][la][1:] for i in keep])
                    XB = np.concatenate([S[B]["corpus"][i][lb][1:] for i in keep])
                    na, nb = np.linalg.norm(XA, axis=1), np.linalg.norm(XB, axis=1)
                    ok = (na < 5 * np.median(na)) & (nb < 5 * np.median(nb))
                    R = fit_map(XA[ok], XB[ok], cfg["ridge"])
                    idx = [j for j, p in enumerate(tpairs) if p["key"] != key]
                    dA = np.concatenate([(S[A]["tclean"][j][la] - S[A]["tflip"][j][la])[qpos(tpairs[j])] for j in idx])
                    dB = np.concatenate([(S[B]["tclean"][j][lb] - S[B]["tflip"][j][lb])[qpos(tpairs[j])] for j in idx])
                    D = fit_lin0(dA, dB, cfg["ridge"])
                    Ds = None
                    if cfg.get("sign_fit_rules"):  # 2026-12-13 (H-039): difference map fit on +k/-k twins (+ labels) only
                        idx2 = [j for j, p in enumerate(tpairs) if p["key"] in cfg["sign_fit_rules"] and p["key"] != key]
                        Ds = fit_lin0(np.concatenate([(S[A]["tclean"][j][la] - S[A]["tflip"][j][la])[qpos(tpairs[j])] for j in idx2]),
                                      np.concatenate([(S[B]["tclean"][j][lb] - S[B]["tflip"][j][lb])[qpos(tpairs[j])] for j in idx2]),
                                      cfg["ridge"])
                    others = [j for j, p in enumerate(pairs) if p["key"] != key and p["key"].startswith("operator")]
                    for k, p in enumerate(pairs):
                        if p["key"] != key:
                            continue
                        pr = (p["a_c"], p["a_f"])
                        Mc, Mf = margin(p["ic"], pr), margin(p["if_"], pr)
                        row = dict(f=f, A=A, B=B, key=key, pair=k, Mc=Mc, Mf=Mf)
                        if Mc - Mf < cfg["min_gap"]:
                            row["used"] = False; rows.append(row); continue
                        row["used"] = True
                        Q = qpos(p)
                        base = S[B]["flip"][k][lb][Q].astype(np.float64)
                        dAk = (S[A]["clean"][k][la] - S[A]["flip"][k][la])[Q]
                        delta = {"own": (S[B]["clean"][k][lb] - S[B]["flip"][k][lb])[Q].astype(np.float64),
                                 "diff_out": D(dAk),
                                 "ridge": R(S[A]["clean"][k][la][Q]) - R(S[A]["flip"][k][la][Q])}
                        row["rel"] = float(np.linalg.norm(delta["own"]) / np.linalg.norm(base))  # 2026-12-13 (H-040): footprint
                        if Ds is not None:
                            delta["diff_sign"] = Ds(dAk)
                        oth = [j for j in others if len(qpos(pairs[j])) == len(Q)]
                        if oth:
                            j = oth[int(rng.integers(len(oth)))]
                            delta["other"] = D((S[A]["clean"][j][la] - S[A]["flip"][j][la])[qpos(pairs[j])])
                            row["other_key"] = pairs[j]["key"]
                        u = rng.standard_normal(base.shape); u /= np.linalg.norm(u, axis=1, keepdims=True)
                        delta["rand"] = u * np.linalg.norm(delta["diff_out"], axis=1, keepdims=True)
                        for nm, dl in delta.items():
                            for al in cfg["alphas"]:
                                if nm == "own" and al != 1:
                                    continue
                                m_ = margin(p["if_"], pr, lb, Q, base + al * dl)
                                row[f"{nm}|{al:g}"] = (m_ - Mf) / (Mc - Mf)
                        rows.append(row)
                log(f"[lpatch] B={B} f={f} A={A} done")
        dump(dict(B=B, rows=rows), path)
        log(f"[lpatch] B={B} {time.time() - t0:.0f}s")
        del model
    log("[lpatch] done")


if __name__ == "__main__":
    main()
