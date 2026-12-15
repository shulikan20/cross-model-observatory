"""EXPLORATORY diagnostic (2026-12-15, after seeing ORG-4 world 1): is the random-init floor of the position-code
transfer a stable baseline, or a coin flip on sign?

Observation that prompted it: the floor map (rand0 -> Y) gave cos(mapped, own) of -0.7..-0.9 in ORG-2/3 (floor rho
0.03) but +0.7..+0.9 in ORG-4 world 1 (floor rho 0.86). The pre-registered floor used one random net (rand0).

For each analysed recipient Y and K random nets X (seeds 10000+k; k=0,1 are the runs' rand0/rand1), and for each
trained donor X, with exactly the ORG-2 procedure (ridge map per position fit on MAX/MIN inputs, position code mapped,
rescaled to Y's own code norm, added at alpha to SECOND inputs on eval pairs):
  cos(mapped, own), switch rate, rho = (mapped - sham) / (own - sham).
Mechanism check: within each net, s = cos(pos code, size code) summed over positions. If the map carries the
rule-token contrast it was fit on (MAX vs MIN), sign(cos floor) should follow sign(s_X) * sign(s_Y).
Usage: python3 experiments/p2_org_floor.py <run> [K]
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # run as a script by the worker

import numpy as np
import torch
import yaml

from experiments.p2_org2 import answers, make_edit, states
from lab.organisms import RULES, TinyLM, World
from lab.runs import dump

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main(run_name, K=20):
    run = os.path.join(ROOT, "runs", run_name)
    cfg = yaml.safe_load(open(os.path.join(run, "config.yaml")))
    res = __import__("json").load(open(os.path.join(run, "results.json")))
    torch.set_num_threads(4)
    w = World(n=cfg["n_entities"], seed=cfg["world_seed"])
    fit_pairs = sorted(set(w.train_pairs["A"]) | set(w.train_pairs["B"]))
    Xev = {r: w.dataset(w.eval_pairs, [r]) for r in RULES}
    Xfit = {r: w.dataset(fit_pairs, [r]) for r in RULES}
    L, P = cfg["layer"], [2, 3, 4]
    nets = {}
    for nm in res["analysed"]:
        m = TinyLM(len(w.vocab), d=cfg["d"], layers=cfg["layers"]); m.load_state_dict(torch.load(os.path.join(run, f"{nm}.pt"))); m.eval()
        nets[nm] = m
    for k in range(K):
        torch.manual_seed(10_000 + k)
        m = TinyLM(len(w.vocab), d=cfg["d"], layers=cfg["layers"]); m.eval(); nets[f"rand{k}"] = m
    S, code, sgn = {}, {}, {}
    for nm, m in nets.items():
        S[nm] = {r: states(m, Xfit[r])[L + 1] for r in RULES}
        code[nm] = {"pos": S[nm]["FIRST"].mean(0) - S[nm]["SECOND"].mean(0), "size": S[nm]["MAX"].mean(0) - S[nm]["MIN"].mean(0)}
        a, b = code[nm]["pos"][P], code[nm]["size"][P]
        sgn[nm] = float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    tgt = Xev["FIRST"][:, -1].numpy()
    rows = []
    for Y in res["analysed"]:
        my = nets[Y]
        own = code[Y]["pos"][P]
        sham = np.mean(answers(my, Xev["SECOND"], make_edit(L, P, lambda h: h + 0.0)) == tgt)
        so = {al: np.mean(answers(my, Xev["SECOND"], make_edit(L, P, lambda h, v=torch.tensor(own).float(), al=al: h + al * v)) == tgt) for al in cfg["alphas"]}
        for X in nets:
            if X == Y:
                continue
            mapped = []
            for p_ in P:
                Ax = np.concatenate([S[X][r][:, p_] for r in ("MAX", "MIN")]); Ay = np.concatenate([S[Y][r][:, p_] for r in ("MAX", "MIN")])
                Xc = Ax - Ax.mean(0); G = Xc.T @ Xc
                W = np.linalg.solve(G + cfg["ridge"] * np.trace(G) / len(G) * np.eye(len(G)), Xc.T @ (Ay - Ay.mean(0)))
                mapped.append(code[X]["pos"][p_] @ W)
            mapped = np.stack(mapped)
            mapped = mapped * (np.linalg.norm(own, axis=-1, keepdims=True) / (np.linalg.norm(mapped, axis=-1, keepdims=True) + 1e-12))
            cos = float((own * mapped).sum() / (np.linalg.norm(own) * np.linalg.norm(mapped)))
            row = dict(X=X, Y=Y, kind="floor" if X.startswith("rand") else ("same" if X[0] == Y[0] else "disjoint"), cos=cos, sX=sgn[X], sY=sgn[Y])
            for al in cfg["alphas"]:
                sm = np.mean(answers(my, Xev["SECOND"], make_edit(L, P, lambda h, v=torch.tensor(mapped).float(), al=al: h + al * v)) == tgt)
                row[f"rho|{al:g}"] = float((sm - sham) / (so[al] - sham)) if so[al] - sham > 0.05 else None
            rows.append(row)
    lines = [f"EXPLORATORY floor diagnostic, run {run_name}, K={K} random nets, positions {P}, layer {L}"]
    for kind in ("same", "disjoint", "floor"):
        R = [r for r in rows if r["kind"] == kind]
        c = np.array([r["cos"] for r in R])
        line = f"{kind:9s} n={len(R):3d}  cos mean {c.mean():+.2f}  |cos| mean {np.abs(c).mean():.2f}  frac cos>0 {np.mean(c > 0):.2f}"
        for al in cfg["alphas"]:
            v = [r[f"rho|{al:g}"] for r in R if r[f"rho|{al:g}"] is not None]
            line += f"  rho@{al:g} {np.mean(v):.2f} (n{len(v)})"
        agree = np.mean([np.sign(r["cos"]) == np.sign(r["sX"] * r["sY"]) for r in R])
        line += f"  sign(cos)==sign(sX*sY) {agree:.2f}"
        lines.append(line)
    lines.append("per-net s = cos(pos code, size code): " + ", ".join(f"{k}:{v:+.2f}" for k, v in sgn.items() if not k.startswith("rand") or int(k[4:]) < 6))
    lines.append(f"random nets: frac s>0 {np.mean([v > 0 for k, v in sgn.items() if k.startswith('rand')]):.2f}")
    txt = "\n".join(lines); print(txt)
    out = os.path.join(run, "floor_diag"); os.makedirs(out, exist_ok=True)
    dump(dict(rows=rows, s=sgn, K=K), os.path.join(out, "results.json")); open(os.path.join(out, "summary.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20)
