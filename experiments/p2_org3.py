"""ORG-3 (FINDINGS 2026-12-15 ORG-2 diagnosis): the max/min variable at the operand positions depends on operand order,
so the order-averaged size code cancels. Here the size code is defined PER ORDER (larger-first / larger-second):
code_o = mean(state | MAX, order o) - mean(state | MIN, order o) at positions P after block 0, over non-eval inputs.

Uses the ORG-2 models (runs/p2-org2/*.pt) and ORG-2's analysed seeds; no training.
Per analysed model, on eval pairs, for P in cfg positions:
  dose   add alpha * code_{order(input)} to MIN inputs; P(answer becomes the MAX answer). Controls: sham, a random
         direction norm-matched per position and order.
  x1     on MAX inputs, set the per-position component along unit code_{order} to the MIN input's value; flip rate.
  xfull  full-state swap at P (ceiling).
Cross-model (X -> Y, kinds same / disjoint / floor = rand0): one ridge map per position fit on FIRST/SECOND inputs only
(no size contrast in the fit), map both per-order codes, rescale per position to Y's own code norm, dose into Y's MIN
inputs order-matched. Same for the position code (map fit on MAX/MIN inputs only), as a replication of ORG-2.
"""
import argparse
import itertools
import json
import os

import numpy as np
import torch
import yaml

from lab.organisms import RULES, TinyLM, World
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def pk(P):
    return "p" + "-".join(map(str, P))


@torch.no_grad()
def states(m, X):
    _, S = m(X[:, :-1], return_states=True)
    return [s.double().numpy() for s in S]


@torch.no_grad()
def answers(m, X, edit=None):
    return m(X[:, :-1], edit=edit)[:, -1].argmax(-1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_org3.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    torch.set_num_threads(cfg.get("threads", 1))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    src = os.path.join(ROOT, "runs", cfg["models_from"])
    analysed = json.load(open(os.path.join(src, "results.json")))["analysed"][: cfg.get("max_models", 99)]
    w = World(n=cfg["n_entities"], seed=cfg["world_seed"])
    L = cfg["layer"]
    E = w.eval_pairs
    fit_pairs = sorted(set(w.train_pairs["A"]) | set(w.train_pairs["B"]))
    Xev = {r: w.dataset(E, [r]) for r in RULES}
    Xfit = {r: w.dataset(fit_pairs, [r]) for r in RULES}

    def order(X):  # True if the first operand is the larger
        return np.array([w.mag[int(w.vocab[int(x)][1:])] > w.mag[int(w.vocab[int(y)][1:])] for x, y in zip(X[:, 2], X[:, 3])])

    oev = {r: order(Xev[r]) for r in RULES}
    ofit = {r: order(Xfit[r]) for r in RULES}

    def load(nm):
        m = TinyLM(len(w.vocab), d=cfg["d"], layers=cfg["layers"])
        if nm.startswith("rand"):
            torch.manual_seed(10_000 + int(nm[4:]))
            m = TinyLM(len(w.vocab), d=cfg["d"], layers=cfg["layers"])
        else:
            m.load_state_dict(torch.load(os.path.join(src, f"{nm}.pt")))
        return m.eval()

    models = {nm: load(nm) for nm in analysed + [f"rand{s}" for s in range(cfg["n_rand"])]}

    def codes(m):
        """per-order size codes and the position code, [T, d] per layer index L+1."""
        S = {r: states(m, Xfit[r])[L + 1] for r in RULES}
        size = {o: S["MAX"][ofit["MAX"] == o].mean(0) - S["MIN"][ofit["MIN"] == o].mean(0) for o in (True, False)}
        pos = S["FIRST"].mean(0) - S["SECOND"].mean(0)
        return size, pos

    def edit_add(P, V, o_mask):
        """add at positions P: V is {order: [k, d]} (chosen per row by o_mask) or a single [k, d]."""
        if isinstance(V, dict):
            add = torch.stack([torch.as_tensor(V[bool(o)]) for o in o_mask]).float()  # [N, k, d]
        else:
            add = torch.as_tensor(V).float()[None]

        def f(h):
            h = h.clone(); h[:, P] = h[:, P] + add
            return h
        return (L, f)

    res = dict(models={}, cross=[], analysed=analysed)
    for nm, m in models.items():
        size, pos = codes(m)
        m._size, m._pos = size, pos
        out = {}
        for P in cfg["positions"]:
            c = {o: torch.tensor(size[o][P]) for o in (True, False)}
            g = torch.Generator().manual_seed(11 + sum(P))
            rnd = {}
            for o in (True, False):
                r_ = torch.randn(c[o].shape, generator=g, dtype=torch.float64)
                rnd[o] = r_ / r_.norm(dim=-1, keepdim=True) * c[o].norm(dim=-1, keepdim=True)
            tgt = Xev["MAX"][:, -1].numpy()
            om = oev["MIN"]
            out[f"sham:size|{pk(P)}"] = float(np.mean(answers(m, Xev["MIN"]) == tgt))
            for al in cfg["alphas"]:
                out[f"dose:size|{pk(P)}|{al:g}"] = float(np.mean(answers(m, Xev["MIN"], edit_add(P, {o: al * c[o] for o in c}, om)) == tgt))
                out[f"rand:size|{pk(P)}|{al:g}"] = float(np.mean(answers(m, Xev["MIN"], edit_add(P, {o: al * rnd[o] for o in rnd}, om)) == tgt))
            # interchange on MAX inputs with order-matched unit directions
            hf = torch.tensor(states(m, Xev["MIN"])[L + 1][:, P]).float()
            U = torch.stack([(c[bool(o)] / (c[bool(o)].norm(dim=-1, keepdim=True) + 1e-12)).float() for o in oev["MAX"]])

            def x1(h, U=U, hf=hf, P=P):
                h = h.clone(); hp = h[:, P]
                h[:, P] = hp + ((hf - hp) * U).sum(-1, keepdim=True) * U
                return h

            def xf(h, hf=hf, P=P):
                h = h.clone(); h[:, P] = hf
                return h
            mn = Xev["MIN"][:, -1].numpy()
            out[f"x1:size|{pk(P)}"] = float(np.mean(answers(m, Xev["MAX"], (L, x1)) == mn))
            out[f"xfull:size|{pk(P)}"] = float(np.mean(answers(m, Xev["MAX"], (L, xf)) == mn))
            out[f"order_cos|{pk(P)}"] = float((size[True][P] * size[False][P]).sum() / (np.linalg.norm(size[True][P]) * np.linalg.norm(size[False][P]) + 1e-12))
        res["models"][nm] = out
        log(f"[org3] {nm}: " + " ".join(f"{k}={v:.2f}" for k, v in out.items() if "|1" in k or "x" in k[:5] or "sham" in k))

    names = list(models)
    for X, Y in itertools.permutations(names, 2):
        if Y.startswith("rand"):
            continue
        kind = "floor" if X.startswith("rand") else ("same" if X[0] == Y[0] else "disjoint")
        if kind == "floor" and X != "rand0":
            continue
        mx, my = models[X], models[Y]
        for P in cfg["cross_positions"]:
            row = dict(X=X, Y=Y, kind=kind, pos=pk(P))
            for crit, fit_rules in (("size", ("FIRST", "SECOND")), ("pos", ("MAX", "MIN"))):
                Ws, r2s = {}, []
                for p_ in P:
                    Ax = np.concatenate([states(mx, Xfit[r])[L + 1][:, p_] for r in fit_rules])
                    Ay = np.concatenate([states(my, Xfit[r])[L + 1][:, p_] for r in fit_rules])
                    Xc = Ax - Ax.mean(0); G = Xc.T @ Xc
                    W = np.linalg.solve(G + cfg["ridge"] * np.trace(G) / len(G) * np.eye(len(G)), Xc.T @ (Ay - Ay.mean(0)))
                    r2s.append(1 - np.sum((Xc @ W - (Ay - Ay.mean(0))) ** 2) / np.sum((Ay - Ay.mean(0)) ** 2)); Ws[p_] = W
                row[f"map_r2|{crit}"] = float(np.mean(r2s))

                def mp(v):  # map [k, d] from X to Y space, per position
                    return np.stack([v[i] @ Ws[p_] for i, p_ in enumerate(P)])

                def rescale(v, ref):
                    return v * (np.linalg.norm(ref, axis=-1, keepdims=True) / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12))
                if crit == "size":
                    own = {o: my._size[o][P] for o in (True, False)}
                    mapped = {o: rescale(mp(mx._size[o][P]), own[o]) for o in (True, False)}
                    cos = float(np.mean([(own[o] * mapped[o]).sum() / (np.linalg.norm(own[o]) * np.linalg.norm(mapped[o]) + 1e-12) for o in own]))
                    tgt, Xi, om = Xev["MAX"][:, -1].numpy(), Xev["MIN"], oev["MIN"]
                    for al in cfg["alphas"]:
                        so = np.mean(answers(my, Xi, edit_add(P, {o: torch.tensor(al * own[o]) for o in own}, om)) == tgt)
                        sm = np.mean(answers(my, Xi, edit_add(P, {o: torch.tensor(al * mapped[o]) for o in own}, om)) == tgt)
                        row[f"size|{al:g}"] = dict(own=float(so), mapped=float(sm), cos=cos)
                else:
                    own = my._pos[P]; mapped = rescale(mp(mx._pos[P]), own)
                    cos = float((own * mapped).sum() / (np.linalg.norm(own) * np.linalg.norm(mapped) + 1e-12))
                    tgt, Xi = Xev["FIRST"][:, -1].numpy(), Xev["SECOND"]
                    for al in cfg["alphas"]:
                        so = np.mean(answers(my, Xi, edit_add(P, torch.tensor(al * own), None)) == tgt)
                        sm = np.mean(answers(my, Xi, edit_add(P, torch.tensor(al * mapped), None)) == tgt)
                        row[f"pos|{al:g}"] = dict(own=float(so), mapped=float(sm), cos=cos)
            res["cross"].append(row)
        log(f"[org3] cross {X}->{Y} ({kind}) done")
    dump(res, os.path.join(run, "results.json"))
    log("[org3] done")


if __name__ == "__main__":
    main()
