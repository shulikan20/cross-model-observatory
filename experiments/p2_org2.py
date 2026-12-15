"""ORG-2 = ORG-1 with edits on SETS of positions (FINDINGS 2026-12-15 ORG-1 diagnosis: the rule is held at the operand
positions after block 0) and more seeds, of which the first `use_seeds` competent ones per condition are analysed.
Positions are lists, e.g. [2, 3, 4]; codes, unit directions and cross-model ridge maps are per position.

ORG-1 docstring follows.
ORG-1 (D-044, M3): model organisms with known latents. Does cross-model transfer of a criterion code depend on
shared training data? And do our intervention methods behave sensibly where the ground truth is known?

Train S seeds on each of two disjoint halves (A, B) of the same world's non-evaluation pairs; random-init floor.
Per model (residual after each block, position p: 1 = rule token, 4 = ARROW, the prediction position):
  competence   accuracy on the held-out evaluation pairs (far magnitude gaps, never trained), per rule.
  codes        size = mean state(MAX) - state(MIN), position = mean state(FIRST) - state(SECOND), over train inputs.
  dose         add alpha * code (alpha relative to the code's own norm) to MIN / SECOND inputs on eval pairs at
               (layer, position); P(switch to the MAX / FIRST answer). Cross-criterion: size code added to SECOND
               inputs, order-signed P(pick the larger) - sham.
  interchange  on MAX inputs, set the rank-1 component along the unit size code to its value in the matching MIN
               input (same pair, same order); flip fraction to the MIN answer. Same for FIRST/SECOND. Full-state
               swap at that (layer, position) as the ceiling.
  magnitude    leave-4-entities-out ridge R^2 of latent magnitude from the entity embedding.
Cross-model, for ordered pairs (X, Y) of kind same-data (A_i -> A_j), disjoint-data (A_i -> B_j), floor (rand -> Y):
  ridge map X -> Y fit on states of all non-evaluation inputs at (layer, position);
  transfer     add alpha * map(code_X) (rescaled to Y's own code norm) to Y's MIN inputs on eval pairs; switch rate
               relative to Y's own code at the same norm (ratio).
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import torch
import yaml

from lab.organisms import RULES, TinyLM, World, accuracy, train
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@torch.no_grad()
def states(m, X):
    _, S = m(X[:, :-1], return_states=True)
    return [s.double().numpy() for s in S]  # list over layers (0 = embeddings), each [N, 5, d]


@torch.no_grad()
def answers(m, X, edit=None):
    return m(X[:, :-1], edit=edit)[:, -1].argmax(-1).numpy()


def pk(P):
    return "p" + "-".join(map(str, P))


def make_edit(layer, pos, fn):
    def f(h):
        h = h.clone(); h[:, pos] = fn(h[:, pos]); return h
    return (layer, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_org2.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    torch.set_num_threads(cfg.get("threads", 1))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    w = World(n=cfg["n_entities"], seed=cfg["world_seed"])
    tid = w.tid
    E = w.eval_pairs
    fit_pairs = sorted(set(w.train_pairs["A"]) | set(w.train_pairs["B"]))
    Xev = {r: w.dataset(E, [r]) for r in RULES}
    Xfit = {r: w.dataset(fit_pairs, [r]) for r in RULES}
    tok = lambda e: tid[f"E{e}"]  # noqa: E731
    ans = lambda r, X: X[:, -1].numpy()  # noqa: E731

    # ---- train / load models ----
    models = {}
    for cond in ("A", "B"):
        for s in range(cfg["seeds"]):
            nm = f"{cond}{s}"
            p = os.path.join(run, f"{nm}.pt")
            if os.path.exists(p):
                m = TinyLM(len(w.vocab), d=cfg["d"], layers=cfg["layers"]); m.load_state_dict(torch.load(p)); m.eval()
            else:
                t0 = time.time()
                m = train(w, cond, 1000 * s + (0 if cond == "A" else 1), steps=cfg["steps"], d=cfg["d"],
                          layers=cfg["layers"], wd=cfg["wd"], log=log)
                torch.save(m.state_dict(), p); log(f"[org2] trained {nm} ({time.time() - t0:.0f}s)")
            models[nm] = m
    for s in range(cfg["n_rand"]):
        torch.manual_seed(10_000 + s)
        m = TinyLM(len(w.vocab), d=cfg["d"], layers=cfg["layers"]); m.eval(); models[f"rand{s}"] = m

    res = dict(models={}, cross=[])
    L, P_sets = cfg["layer"], cfg["positions"]
    # pair index for matching MAX/MIN inputs: datasets are built in identical pair/order order per rule
    for nm, m in models.items():
        out = dict(acc_eval=accuracy(m, w, E), acc_train_half=None)
        if nm[0] in "AB":
            out["acc_train_half"] = accuracy(m, w, w.train_pairs[nm[0]])
        out["competent"] = bool(min(out["acc_eval"].values()) >= cfg["gate"])
        Sf = {r: states(m, Xfit[r]) for r in RULES}
        code = {"size": {l: Sf["MAX"][l].mean(0) - Sf["MIN"][l].mean(0) for l in range(len(Sf["MAX"]))},
                "pos": {l: Sf["FIRST"][l].mean(0) - Sf["SECOND"][l].mean(0) for l in range(len(Sf["MAX"]))}}
        m._codes = code
        # magnitude probe (leave-4-out ridge from the entity embeddings)
        emb = m.emb.weight.detach().double().numpy()[[tok(e) for e in range(w.n)]]
        mag = np.array(w.mag, float)
        pred = np.zeros(w.n)
        idx = np.random.default_rng(0).permutation(w.n)
        for k in range(0, w.n, 4):
            te = idx[k:k + 4]; tr = np.setdiff1d(np.arange(w.n), te)
            Xc = emb[tr] - emb[tr].mean(0); G = Xc.T @ Xc
            beta = np.linalg.solve(G + 1e-2 * np.trace(G) / len(G) * np.eye(len(G)), Xc.T @ (mag[tr] - mag[tr].mean()))
            pred[te] = (emb[te] - emb[tr].mean(0)) @ beta + mag[tr].mean()
        out["mag_r2"] = float(1 - np.sum((pred - mag) ** 2) / np.sum((mag - mag.mean()) ** 2))
        # dose + interchange per position SET (codes [k, d]; per-position unit directions)
        for P in P_sets:
            for crit, (r_to, r_from) in (("size", ("MAX", "MIN")), ("pos", ("FIRST", "SECOND"))):
                c = torch.tensor(code[crit][L + 1][P])  # [k, d]
                tgt = ans(r_to, Xev[r_to])
                g = torch.Generator().manual_seed(7 + sum(P))
                rnd = torch.randn(c.shape, generator=g, dtype=torch.float64)
                rnd = rnd / rnd.norm(dim=-1, keepdim=True) * c.norm(dim=-1, keepdim=True)  # norm-matched per position
                out[f"sham:{crit}|{pk(P)}"] = float(np.mean(answers(m, Xev[r_from], make_edit(L, P, lambda h: h + 0.0)) == tgt))
                for al in cfg["alphas"]:
                    a_ = answers(m, Xev[r_from], make_edit(L, P, lambda h, c=c, al=al: h + al * c.float()))
                    out[f"dose:{crit}|{pk(P)}|{al:g}"] = float(np.mean(a_ == tgt))
                    a_ = answers(m, Xev[r_from], make_edit(L, P, lambda h, c=rnd, al=al: h + al * c.float()))
                    out[f"rand:{crit}|{pk(P)}|{al:g}"] = float(np.mean(a_ == tgt))
                u = (c / (c.norm(dim=-1, keepdim=True) + 1e-12)).float()  # [k, d]
                Sfrom = states(m, Xev[r_from])
                hf = torch.tensor(Sfrom[L + 1][:, P]).float()  # [N, k, d]

                def x1(h, u=u, hf=hf):
                    return h + ((hf - h) * u).sum(-1, keepdim=True) * u
                a_ = answers(m, Xev[r_to], make_edit(L, P, x1))
                out[f"x1:{crit}|{pk(P)}"] = float(np.mean(a_ == ans(r_from, Xev[r_from])))
                a_ = answers(m, Xev[r_to], make_edit(L, P, lambda h, hf=hf: hf))
                out[f"xfull:{crit}|{pk(P)}"] = float(np.mean(a_ == ans(r_from, Xev[r_from])))
            c = torch.tensor(code["size"][L + 1][P]).float()
            Xs = Xev["SECOND"]; first, second = Xs[:, 2].numpy(), Xs[:, 3].numpy()
            larger = np.where([w.mag[int(w.vocab[f][1:])] > w.mag[int(w.vocab[s][1:])] for f, s in zip(first, second)], first, second)
            base = np.mean(answers(m, Xs) == larger)
            for al in cfg["alphas"]:
                out[f"cross:size->SECOND|{pk(P)}|{al:g}"] = float(np.mean(answers(m, Xs, make_edit(L, P, lambda h, al=al: h + al * c)) == larger) - base)
        res["models"][nm] = out
        log(f"[org2] {nm}: eval acc {({k: round(v, 2) for k, v in out['acc_eval'].items()})} competent={out['competent']} mag_r2={out['mag_r2']:.2f}")

    # ---- selection: first `use_seeds` competent seeds per condition (competence gate fixed in advance) ----
    use = []
    for cond in ("A", "B"):
        ok = [f"{cond}{s}" for s in range(cfg["seeds"]) if res["models"][f"{cond}{s}"]["competent"]]
        use += ok[: cfg["use_seeds"]]
        log(f"[org2] condition {cond}: competent {len(ok)}/{cfg['seeds']}; analysed {ok[: cfg['use_seeds']]}")
    res["analysed"] = use
    # ---- cross-model transfer ----
    names = use + [k for k in models if k.startswith("rand")]
    for X, Y in itertools.permutations(names, 2):
        if Y.startswith("rand"):
            continue
        kind = "floor" if X.startswith("rand") else ("same" if X[0] == Y[0] else "disjoint")
        if kind == "floor" and X != "rand0":
            continue
        mx, my = models[X], models[Y]
        for P in cfg["cross_positions"]:
            row = dict(X=X, Y=Y, kind=kind, pos=pk(P))
            for crit, (r_to, r_from) in (("size", ("MAX", "MIN")), ("pos", ("FIRST", "SECOND"))):
                # The map is fit WITHOUT the contrast under test (2026-12-15, before ORG-2 results): a least-squares
                # map fit on inputs of both rules reproduces their mean difference almost by construction whenever X
                # encodes the rule token. So the size code is mapped with a map fit on FIRST/SECOND inputs only, and
                # vice versa. One ridge map per position in the set.
                fit_rules = ("FIRST", "SECOND") if crit == "size" else ("MAX", "MIN")
                Ws, r2s = {}, []
                for p_ in P:
                    Ax = np.concatenate([states(mx, Xfit[r])[L + 1][:, p_] for r in fit_rules])
                    Ay = np.concatenate([states(my, Xfit[r])[L + 1][:, p_] for r in fit_rules])
                    mux, muy = Ax.mean(0), Ay.mean(0); Xc = Ax - mux
                    G = Xc.T @ Xc
                    W = np.linalg.solve(G + cfg["ridge"] * np.trace(G) / len(G) * np.eye(len(G)), Xc.T @ (Ay - muy))
                    r2s.append(1 - np.sum((Xc @ W - (Ay - muy)) ** 2) / np.sum((Ay - muy) ** 2)); Ws[p_] = W
                row[f"map_r2|{crit}"] = float(np.mean(r2s))
                own = my._codes[crit][L + 1][P]  # [k, d]
                mapped = np.stack([mx._codes[crit][L + 1][p_] @ Ws[p_] for p_ in P])
                mapped = mapped * (np.linalg.norm(own, axis=-1, keepdims=True) / (np.linalg.norm(mapped, axis=-1, keepdims=True) + 1e-12))
                tgt = ans(r_to, Xev[r_to])
                for al in cfg["alphas"]:
                    so = np.mean(answers(my, Xev[r_from], make_edit(L, P, lambda h, v=torch.tensor(own).float(), al=al: h + al * v)) == tgt)
                    sm = np.mean(answers(my, Xev[r_from], make_edit(L, P, lambda h, v=torch.tensor(mapped).float(), al=al: h + al * v)) == tgt)
                    row[f"{crit}|{al:g}"] = dict(own=float(so), mapped=float(sm), cos=float((own * mapped).sum() / (np.linalg.norm(own) * np.linalg.norm(mapped) + 1e-12)))
            res["cross"].append(row)
        log(f"[org2] cross {X}->{Y} ({kind}) done")
    dump(res, os.path.join(run, "results.json"))
    log("[org2] done")


if __name__ == "__main__":
    main()
