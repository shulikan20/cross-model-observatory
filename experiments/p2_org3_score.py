"""Score ORG-3 (written before results; FINDINGS 2026-12-15 "Pre-registration: ORG-3"). P = p2-3-4.
M3-a': per-order size code - random >= 0.4 at alpha 1 in >= 4/5 analysed models per condition.
H-083 (size) and position replication: alpha* = smallest alpha with mean own switch (minus Y's sham) >= 0.5 over Y;
rho = (mapped - sham_Y) / (own - sham_Y), pairs with own - sham <= 0.05 dropped; averaged within kind.
supported: rho_d >= 0.8 rho_s and rho_d >= rho_f + 0.3; killed: rho_d < 0.5 rho_s; else partial; unreadable if no alpha*.
For the position code no per-model sham is stored in ORG-3; sham is taken from the source ORG-2-style run (same models, same edit site).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PK = "p2-3-4"


def main(name="p2-org3"):
    run = os.path.join(ROOT, "runs", name)
    r = json.load(open(os.path.join(run, "results.json")))
    M, an = r["models"], r["analysed"]
    import yaml
    src = yaml.safe_load(open(os.path.join(run, "config.yaml"))).get("models_from", "p2-org2")
    org2 = json.load(open(os.path.join(ROOT, "runs", src, "results.json")))["models"]
    lines, out = [], {}
    m3 = {}
    for c in "AB":
        ks = [k for k in an if k.startswith(c)]
        d = [M[k][f"dose:size|{PK}|1"] - M[k][f"rand:size|{PK}|1"] for k in ks]
        m3[c] = dict(n_pass=int(sum(x >= 0.4 for x in d)), n=len(d), diffs=[round(x, 3) for x in d])
    out["m3a"] = dict(cells=m3, passes=bool(all(v["n_pass"] >= 4 for v in m3.values())))
    lines.append(f"M3-a' (per-order size): passes={out['m3a']['passes']}  " + "; ".join(f"{k} {v['n_pass']}/{v['n']} {v['diffs']}" for k, v in m3.items()))
    lines.append("  per model (alpha 1): " + "  ".join(
        f"{k}: dose {M[k][f'dose:size|{PK}|1']:.2f} rand {M[k][f'rand:size|{PK}|1']:.2f} x1 {M[k][f'x1:size|{PK}']:.2f} xfull {M[k][f'xfull:size|{PK}']:.2f} ordcos {M[k][f'order_cos|{PK}']:+.2f}"
        for k in an))
    sham = {"size": lambda y: M[y][f"sham:size|{PK}"], "pos": lambda y: org2[y][f"sham:pos|{PK}"]}
    rows = [x for x in r["cross"] if x["pos"] == PK]
    alphas = sorted({float(k.split("|")[1]) for x in rows for k in x if k.startswith("size|")})
    out["verdict"] = {}
    for crit in ("size", "pos"):
        astar = None
        for al in alphas:
            own = [x[f"{crit}|{al:g}"]["own"] - sham[crit](x["Y"]) for x in rows]
            if own and np.mean(own) >= 0.5:
                astar = al; break
        if astar is None:
            out["verdict"][crit] = dict(verdict="UNREADABLE (own code never reaches 0.5 above sham)")
            lines.append(f"{'H-083 size' if crit == 'size' else 'position replication'}: UNREADABLE  own means " + str(
                {al: round(float(np.mean([x[f'{crit}|{al:g}']['own'] - sham[crit](x['Y']) for x in rows])), 2) for al in alphas}))
            continue
        rho = {}
        for kind in ("same", "disjoint", "floor"):
            v = []
            for x in rows:
                if x["kind"] != kind:
                    continue
                o, mp, s = x[f"{crit}|{astar:g}"]["own"], x[f"{crit}|{astar:g}"]["mapped"], sham[crit](x["Y"])
                if o - s > 0.05:
                    v.append((mp - s) / (o - s))
            cs = [x[f"{crit}|{astar:g}"]["cos"] for x in rows if x["kind"] == kind]
            r2 = [x[f"map_r2|{crit}"] for x in rows if x["kind"] == kind]
            rho[kind] = dict(n=len(v), mean=float(np.mean(v)) if v else float("nan"), cos=float(np.mean(cs)), map_r2=float(np.mean(r2)))
        s_, d_, f_ = rho["same"]["mean"], rho["disjoint"]["mean"], rho["floor"]["mean"]
        v = "SUPPORTED" if (d_ >= 0.8 * s_ and d_ >= f_ + 0.3) else ("KILLED" if d_ < 0.5 * s_ else "PARTIAL")
        out["verdict"][crit] = dict(verdict=v, alpha_star=astar, rho=rho)
        lines.append(f"{'H-083 size' if crit == 'size' else 'position replication'}: {v}  alpha*={astar:g}  " + "  ".join(
            f"{k}: rho {x['mean']:.2f} n{x['n']} cos {x['cos']:.2f} mapR2 {x['map_r2']:.2f}" for k, x in rho.items()))
    json.dump(out, open(os.path.join(run, "score.json"), "w"), indent=1)
    open(os.path.join(run, "score.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:])
