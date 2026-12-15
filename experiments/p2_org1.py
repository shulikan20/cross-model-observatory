"""ORG-1 (D-044, M3): model organisms with known latents. Does cross-model transfer of a criterion code depend on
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


def make_edit(layer, pos, fn):
    def f(h):
        h = h.clone(); h[:, pos] = fn(h[:, pos]); return h
    return (layer, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_org1.yaml")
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
                torch.save(m.state_dict(), p); log(f"[org1] trained {nm} ({time.time() - t0:.0f}s)")
            models[nm] = m
    for s in range(cfg["n_rand"]):
        torch.manual_seed(10_000 + s)
        m = TinyLM(len(w.vocab), d=cfg["d"], layers=cfg["layers"]); m.eval(); models[f"rand{s}"] = m

    res = dict(models={}, cross=[])
    L, P = cfg["layer"], cfg["positions"]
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
        # dose + interchange per position
        for pos in P:
            for crit, (r_to, r_from) in (("size", ("MAX", "MIN")), ("pos", ("FIRST", "SECOND"))):
                c = torch.tensor(code[crit][L + 1][pos])  # states index: 0 = embeddings, l+1 = after block l
                tgt = ans(r_to, Xev[r_to])
                g = torch.Generator().manual_seed(7 + pos)
                rnd = torch.randn(c.shape, generator=g, dtype=torch.float64); rnd = rnd / rnd.norm() * c.norm()
                out[f"sham:{crit}|p{pos}"] = float(np.mean(answers(m, Xev[r_from], make_edit(L, pos, lambda h: h + 0.0)) == tgt))
                for al in cfg["alphas"]:
                    a_ = answers(m, Xev[r_from], make_edit(L, pos, lambda h, c=c, al=al: h + al * c.float()))
                    out[f"dose:{crit}|p{pos}|{al:g}"] = float(np.mean(a_ == tgt))
                    a_ = answers(m, Xev[r_from], make_edit(L, pos, lambda h, c=rnd, al=al: h + al * c.float()))
                    out[f"rand:{crit}|p{pos}|{al:g}"] = float(np.mean(a_ == tgt))  # norm-matched random direction
                u = c / (c.norm() + 1e-12)
                Sto, Sfrom = states(m, Xev[r_to]), states(m, Xev[r_from])
                hf = torch.tensor(Sfrom[L + 1][:, pos]).float()

                def x1(h, u=u.float(), hf=hf):
                    return h + ((hf - h) @ u)[:, None] * u[None]
                a_ = answers(m, Xev[r_to], make_edit(L, pos, x1))
                out[f"x1:{crit}|p{pos}"] = float(np.mean(a_ == ans(r_from, Xev[r_from])))
                a_ = answers(m, Xev[r_to], make_edit(L, pos, lambda h, hf=hf: hf))
                out[f"xfull:{crit}|p{pos}"] = float(np.mean(a_ == ans(r_from, Xev[r_from])))
            # cross-criterion: size code into SECOND inputs, order-signed toward the larger
            c = torch.tensor(code["size"][L + 1][pos]).float()
            Xs = Xev["SECOND"]; first, second = Xs[:, 2].numpy(), Xs[:, 3].numpy()
            larger = np.where([w.mag[int(w.vocab[f][1:])] > w.mag[int(w.vocab[s][1:])] for f, s in zip(first, second)], first, second)
            base = np.mean(answers(m, Xs) == larger)
            for al in cfg["alphas"]:
                out[f"cross:size->SECOND|p{pos}|{al:g}"] = float(np.mean(answers(m, Xs, make_edit(L, pos, lambda h, al=al: h + al * c)) == larger) - base)
        res["models"][nm] = out
        log(f"[org1] {nm}: eval acc {({k: round(v, 2) for k, v in out['acc_eval'].items()})} competent={out['competent']} mag_r2={out['mag_r2']:.2f}")

    # ---- cross-model transfer ----
    names = list(models)
    for X, Y in itertools.permutations(names, 2):
        if Y.startswith("rand"):
            continue
        kind = "floor" if X.startswith("rand") else ("same" if X[0] == Y[0] else "disjoint")
        if kind == "floor" and X != "rand0":
            continue
        mx, my = models[X], models[Y]
        for pos in cfg["cross_positions"]:  # not the rule token: only 4 distinct states there, a map is trivially exact
            Ax = np.concatenate([states(mx, Xfit[r])[L + 1][:, pos] for r in RULES])
            Ay = np.concatenate([states(my, Xfit[r])[L + 1][:, pos] for r in RULES])
            mux, muy = Ax.mean(0), Ay.mean(0); Xc = Ax - mux
            G = Xc.T @ Xc
            W = np.linalg.solve(G + cfg["ridge"] * np.trace(G) / len(G) * np.eye(len(G)), Xc.T @ (Ay - muy))
            r2 = 1 - np.sum((Xc @ W - (Ay - muy)) ** 2) / np.sum((Ay - muy) ** 2)
            row = dict(X=X, Y=Y, kind=kind, pos=pos, map_r2=float(r2))
            for crit, (r_to, r_from) in (("size", ("MAX", "MIN")), ("pos", ("FIRST", "SECOND"))):
                own = my._codes[crit][L + 1][pos]
                mapped = mx._codes[crit][L + 1][pos] @ W
                mapped = mapped * (np.linalg.norm(own) / (np.linalg.norm(mapped) + 1e-12))
                tgt = ans(r_to, Xev[r_to])
                for al in cfg["alphas"]:
                    so = np.mean(answers(my, Xev[r_from], make_edit(L, pos, lambda h, v=torch.tensor(own).float(), al=al: h + al * v)) == tgt)
                    sm = np.mean(answers(my, Xev[r_from], make_edit(L, pos, lambda h, v=torch.tensor(mapped).float(), al=al: h + al * v)) == tgt)
                    row[f"{crit}|{al:g}"] = dict(own=float(so), mapped=float(sm), cos=float(own @ mapped / (np.linalg.norm(own) * np.linalg.norm(mapped) + 1e-12)))
            res["cross"].append(row)
        log(f"[org1] cross {X}->{Y} ({kind}) done")
    dump(res, os.path.join(run, "results.json"))
    log("[org1] done")


if __name__ == "__main__":
    main()
