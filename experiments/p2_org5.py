"""ORG-5 (FINDINGS 2026-12-15 "Pre-registration: ORG-5"): does code transfer between organisms survive a specific floor?

Follows the ORG-4 diagnosis: a single random-init donor is not a floor (its mapped position code lands on the
recipient's dominant axis with an arbitrary sign; H-084). Here, per world and criterion:
  floor     K random-init donors (seeds 10000+k), per-net mean rho; floor_mean and floor_p90 over nets.
  full      ORG-3 procedure: ridge map per position (fit on the OTHER criterion's inputs), code mapped, rescaled to the
            recipient's own code norm per position, added at alpha (size: per operand order, to MIN inputs; position:
            to SECOND inputs), switch rate; rho = (mapped - sham) / (own - sham) at alpha*.
  proj      the same after removing the recipient's top-k principal directions (per position, of its fit-input states
            over all four rules) from BOTH own and mapped codes; the edit then lives outside the dominant axes.
alpha* (per variant) = smallest alpha in the grid with mean over recipients of (own - sham) >= 0.5; else unreadable.
No training: models come from each world's ORG-2/ORG-4 run (analysed seeds).
Usage: python3 experiments/p2_org5.py --config configs/p2_org5.yaml
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from lab.organisms import RULES, TinyLM, World  # noqa: E402
from lab.runs import Logger, dump, make_run_dir  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@torch.no_grad()
def states(m, X):
    _, S = m(X[:, :-1], return_states=True)
    return [s.double().numpy() for s in S]


@torch.no_grad()
def answers(m, X, edit=None):
    return m(X[:, :-1], edit=edit)[:, -1].argmax(-1).numpy()


def run_world(wcfg, cfg, log):
    src = os.path.join(ROOT, "runs", wcfg["models_from"])
    scfg = yaml.safe_load(open(os.path.join(src, "config.yaml")))
    analysed = json.load(open(os.path.join(src, "results.json")))["analysed"]
    w = World(n=scfg["n_entities"], seed=scfg["world_seed"])
    L, P, K, k_pc = scfg["layer"], cfg["positions"], cfg["n_rand"], cfg["top_k"]
    fit_pairs = sorted(set(w.train_pairs["A"]) | set(w.train_pairs["B"]))
    Xev = {r: w.dataset(w.eval_pairs, [r]) for r in RULES}
    Xfit = {r: w.dataset(fit_pairs, [r]) for r in RULES}

    def order(X):
        return np.array([w.mag[int(w.vocab[int(x)][1:])] > w.mag[int(w.vocab[int(y)][1:])] for x, y in zip(X[:, 2], X[:, 3])])
    oev, ofit = {r: order(Xev[r]) for r in RULES}, {r: order(Xfit[r]) for r in RULES}

    nets = {}
    for nm in analysed:
        m = TinyLM(len(w.vocab), d=scfg["d"], layers=scfg["layers"]); m.load_state_dict(torch.load(os.path.join(src, f"{nm}.pt"))); nets[nm] = m.eval()
    for k in range(K):
        torch.manual_seed(10_000 + k)
        nets[f"rand{k}"] = TinyLM(len(w.vocab), d=scfg["d"], layers=scfg["layers"]).eval()
    S, code, basis = {}, {}, {}
    for nm, m in nets.items():
        S[nm] = {r: states(m, Xfit[r])[L + 1] for r in RULES}
        code[nm] = {"size": {o: S[nm]["MAX"][ofit["MAX"] == o].mean(0)[P] - S[nm]["MIN"][ofit["MIN"] == o].mean(0)[P] for o in (True, False)},
                    "pos": S[nm]["FIRST"].mean(0)[P] - S[nm]["SECOND"].mean(0)[P]}
        if not nm.startswith("rand"):  # recipient's top-k principal directions per position
            B = []
            for p_ in P:
                A = np.concatenate([S[nm][r][:, p_] for r in RULES]); A = A - A.mean(0)
                B.append(np.linalg.svd(A, full_matrices=False)[2][:k_pc])
            basis[nm] = B

    def proj(v, Y):  # v [k, d]: remove Y's top-k PCs per position
        return np.stack([v[i] - basis[Y][i].T @ (basis[Y][i] @ v[i]) for i in range(len(P))])

    def rescale(v, ref):
        return v * (np.linalg.norm(ref, axis=-1, keepdims=True) / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12))

    def edit(V, o_mask=None):
        if isinstance(V, dict):
            add = torch.stack([torch.as_tensor(V[bool(o)]) for o in o_mask]).float()
        else:
            add = torch.as_tensor(V).float()[None]

        def f(h):
            h = h.clone(); h[:, P] = h[:, P] + add
            return h
        return (L, f)

    spec = {"size": (("FIRST", "SECOND"), "MIN", "MAX"), "pos": (("MAX", "MIN"), "SECOND", "FIRST")}

    def switch(Y, crit, V):
        _, r_from, r_to = spec[crit]
        tgt = Xev[r_to][:, -1].numpy()
        e = edit(V, oev[r_from]) if crit == "size" else edit(V)
        return float(np.mean(answers(nets[Y], Xev[r_from], e) == tgt))

    out = dict(world=wcfg["name"], analysed=analysed, own={}, sham={}, cross=[])
    for Y in analysed:
        for crit in ("size", "pos"):
            _, r_from, r_to = spec[crit]
            out["sham"][f"{Y}|{crit}"] = float(np.mean(answers(nets[Y], Xev[r_from]) == Xev[r_to][:, -1].numpy()))
            for var in ("full", "proj"):
                c = code[Y][crit]
                c = {o: proj(c[o], Y) for o in c} if (var == "proj" and crit == "size") else (proj(c, Y) if var == "proj" else c)
                for al in cfg["alphas"]:
                    V = {o: al * c[o] for o in c} if crit == "size" else al * c
                    out["own"][f"{Y}|{crit}|{var}|{al:g}"] = switch(Y, crit, V)
    for Y in analysed:
        for X in nets:
            if X == Y:
                continue
            kind = "floor" if X.startswith("rand") else ("same" if X[0] == Y[0] else "disjoint")
            row = dict(X=X, Y=Y, kind=kind)
            for crit in ("size", "pos"):
                fit_rules = spec[crit][0]
                Ws = []
                for i, p_ in enumerate(P):
                    Ax = np.concatenate([S[X][r][:, p_] for r in fit_rules]); Ay = np.concatenate([S[Y][r][:, p_] for r in fit_rules])
                    Xc = Ax - Ax.mean(0); G = Xc.T @ Xc
                    Ws.append(np.linalg.solve(G + scfg["ridge"] * np.trace(G) / len(G) * np.eye(len(G)), Xc.T @ (Ay - Ay.mean(0))))

                def mp(v):
                    return np.stack([v[i] @ Ws[i] for i in range(len(P))])
                for var in ("full", "proj"):
                    if crit == "size":
                        own = {o: code[Y]["size"][o] for o in (True, False)}
                        mapped = {o: mp(code[X]["size"][o]) for o in own}
                        if var == "proj":
                            own = {o: proj(own[o], Y) for o in own}; mapped = {o: proj(mapped[o], Y) for o in own}
                        mapped = {o: rescale(mapped[o], own[o]) for o in own}
                        cos = float(np.mean([(own[o] * mapped[o]).sum() / (np.linalg.norm(own[o]) * np.linalg.norm(mapped[o]) + 1e-12) for o in own]))
                    else:
                        own = code[Y]["pos"]; mapped = mp(code[X]["pos"])
                        if var == "proj":
                            own, mapped = proj(own, Y), proj(mapped, Y)
                        mapped = rescale(mapped, own)
                        cos = float((own * mapped).sum() / (np.linalg.norm(own) * np.linalg.norm(mapped) + 1e-12))
                    row[f"cos|{crit}|{var}"] = cos
                    for al in cfg["alphas"]:
                        V = {o: al * mapped[o] for o in mapped} if crit == "size" else al * mapped
                        row[f"{crit}|{var}|{al:g}"] = switch(Y, crit, V)
            out["cross"].append(row)
        log(f"[org5] {wcfg['name']}: recipient {Y} done")
    return out


def score(out, cfg):
    """Pre-registered statistics (FINDINGS 'Pre-registration: ORG-5')."""
    an, res = out["analysed"], {}
    for crit in ("size", "pos"):
        for var in ("full", "proj"):
            astar = None
            for al in cfg["alphas"]:
                if np.mean([out["own"][f"{Y}|{crit}|{var}|{al:g}"] - out["sham"][f"{Y}|{crit}"] for Y in an]) >= 0.5:
                    astar = al; break
            key = f"{crit}|{var}"
            if astar is None:
                res[key] = dict(readable=False); continue

            def rho(x):
                Y = x["Y"]; o = out["own"][f"{Y}|{crit}|{var}|{astar:g}"]; s = out["sham"][f"{Y}|{crit}"]
                return (x[f"{crit}|{var}|{astar:g}"] - s) / (o - s) if o - s > 0.05 else None
            k = {}
            for kind in ("same", "disjoint"):
                v = [rho(x) for x in out["cross"] if x["kind"] == kind]; v = [a for a in v if a is not None]
                k[kind] = float(np.mean(v)) if v else float("nan")
            per_net = {}
            for x in out["cross"]:
                if x["kind"] == "floor":
                    r_ = rho(x)
                    if r_ is not None:
                        per_net.setdefault(x["X"], []).append(r_)
            fn = np.array([np.mean(v) for v in per_net.values()])
            cos = {kind: float(np.mean([x[f"cos|{crit}|{var}"] for x in out["cross"] if x["kind"] == kind])) for kind in ("same", "disjoint", "floor")}
            pos_frac = {kind: float(np.mean([x[f"cos|{crit}|{var}"] > 0 for x in out["cross"] if x["kind"] == kind])) for kind in ("same", "disjoint", "floor")}
            d, fm, f90 = k["disjoint"], float(fn.mean()), float(np.percentile(fn, 90))
            res[key] = dict(readable=True, alpha_star=astar, same=k["same"], disjoint=d, floor_mean=fm, floor_p90=f90,
                            floor_per_net=[round(float(a), 3) for a in np.sort(fn)], cos=cos, cos_pos_frac=pos_frac,
                            specific=bool(d >= fm + 0.3 and d >= f90), null=bool(d <= fm + 0.1),
                            data_indep=bool(d >= 0.8 * k["same"]))
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/p2_org5.yaml")
    cfg = yaml.safe_load(open(ap.parse_args().config))
    torch.set_num_threads(cfg.get("threads", 4))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    allres, lines = {}, []
    for wcfg in cfg["worlds"]:
        out = run_world(wcfg, cfg, log)
        dump(out, os.path.join(run, f"results_{wcfg['name']}.json"))
        sc = score(out, cfg); allres[wcfg["name"]] = sc
        for key, v in sc.items():
            if not v["readable"]:
                lines.append(f"{wcfg['name']:6s} {key:10s} UNREADABLE (own code < 0.5 above sham at every alpha)"); continue
            lines.append(f"{wcfg['name']:6s} {key:10s} a*={v['alpha_star']:g} same {v['same']:.2f} disj {v['disjoint']:.2f} floor mean {v['floor_mean']:.2f} p90 {v['floor_p90']:.2f}"
                         f"  cos+ s/d/f {v['cos_pos_frac']['same']:.2f}/{v['cos_pos_frac']['disjoint']:.2f}/{v['cos_pos_frac']['floor']:.2f}"
                         f"  specific={v['specific']} null={v['null']} data_indep={v['data_indep']}")
    # pre-registered tallies over worlds
    for key in ("pos|proj", "size|full", "pos|full", "size|proj"):
        rd = [w for w in allres if allres[w][key]["readable"]]
        lines.append(f"TALLY {key:10s} readable {len(rd)}/{len(allres)}  specific {sum(allres[w][key]['specific'] for w in rd)}  null {sum(allres[w][key]['null'] for w in rd)}  data_indep {sum(allres[w][key]['data_indep'] for w in rd)}")
    dump(allres, os.path.join(run, "score.json"))
    open(os.path.join(run, "score.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main()
