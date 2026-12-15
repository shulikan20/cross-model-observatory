"""Score ORG-1 (written before results; FINDINGS 2026-12-15 "Pre-registration: ORG-1").

competent    eval accuracy >= 0.9 on all 4 rules; a condition counts if >= 4/5 seeds are competent.
alpha*       per criterion: smallest alpha in cfg alphas with mean own-code switch rate (position 4) >= 0.5 over
             competent Y, taken from the cross rows' 'own' values (Y's own code at the same norm).
rho          mapped / own switch rate at alpha*, per (X, Y) with both competent (floor: X = rand0, Y competent);
             averaged within kind (same / disjoint / floor).
H-080        size: supported if rho_disjoint >= 0.8 * rho_same and rho_disjoint >= rho_floor + 0.3;
             killed if rho_disjoint < 0.5 * rho_same; else partial. Position code: same rule, reported separately.
M3-a         dose(code) - dose(rand) at alpha 1, position 4, >= 0.4 in >= 4/5 competent models per condition, both criteria.
M3-b         magnitude R^2 >= 0.5 in competent trained models; <= 0.2 in random-init models.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main(name="p2-org1", pkey="p4"):
    """pkey: position key of the edit set (ORG-1: p4; ORG-2: p2-3-4, cross rows carry the same key)."""
    run = os.path.join(ROOT, "runs", name)
    r = json.load(open(os.path.join(run, "results.json")))
    M = r["models"]
    comp = {k: v["competent"] for k, v in M.items()}
    lines, out = [], dict(competent=comp)
    cond_ok = {}
    for c in "AB":
        ks = [k for k in M if k.startswith(c)]
        cond_ok[c] = sum(comp[k] for k in ks) >= 4 if "analysed" not in r else sum(k.startswith(c) for k in r["analysed"]) >= r.get("_use_seeds", 5)
        lines.append(f"condition {c}: competent {sum(comp[k] for k in ks)}/{len(ks)} -> counts={cond_ok[c]}; "
                     + ", ".join(f"{k}:{min(M[k]['acc_eval'].values()):.2f}" for k in ks))
    out["cond_ok"] = cond_ok
    alphas = sorted({float(k.split("|")[1]) for row in r["cross"] for k in row if k.startswith("size|")})
    cpos = 4 if pkey == "p4" else pkey
    use = set(r.get("analysed", [k for k in M if comp[k]]))
    rows = [x for x in r["cross"] if x["pos"] == cpos and x["Y"] in use and (x["kind"] == "floor" or x["X"] in use)]
    out["h080"] = {}
    for crit in ("size", "pos"):
        astar = None
        for al in alphas:
            own = [x[f"{crit}|{al:g}"]["own"] for x in rows]
            if own and np.mean(own) >= 0.5:
                astar = al; break
        if astar is None:
            out["h080"][crit] = dict(verdict="UNREADABLE (own code never reaches 0.5)")
            lines.append(f"H-080 {crit}: UNREADABLE"); continue
        rho = {}
        for kind in ("same", "disjoint", "floor"):
            # rho above sham (defined 2026-12-15 before ORG-2 results; ORG-1 had no readable rho): (mapped-sham)/(own-sham)
            sh = lambda y: M[y].get(f"sham:{crit}|{pkey}", 0.0)  # noqa: E731
            v = [(x[f"{crit}|{astar:g}"]["mapped"] - sh(x["Y"])) / (x[f"{crit}|{astar:g}"]["own"] - sh(x["Y"])) for x in rows
                 if x["kind"] == kind and x[f"{crit}|{astar:g}"]["own"] - sh(x["Y"]) > 0.05]
            cos = [x[f"{crit}|{astar:g}"]["cos"] for x in rows if x["kind"] == kind]
            r2 = [x.get(f"map_r2|{crit}", x.get("map_r2")) for x in rows if x["kind"] == kind]
            rho[kind] = dict(n=len(v), mean=float(np.mean(v)) if v else float("nan"),
                             lo=float(np.min(v)) if v else float("nan"), hi=float(np.max(v)) if v else float("nan"),
                             cos=float(np.mean(cos)) if cos else float("nan"), map_r2=float(np.mean(r2)) if r2 else float("nan"))
        s, d, f = rho["same"]["mean"], rho["disjoint"]["mean"], rho["floor"]["mean"]
        if not (cond_ok["A"] and cond_ok["B"]):
            v = "NO VERDICT (competence)"
        elif d >= 0.8 * s and d >= f + 0.3:
            v = "SUPPORTED"
        elif d < 0.5 * s:
            v = "KILLED"
        else:
            v = "PARTIAL"
        out["h080"][crit] = dict(verdict=v, alpha_star=astar, rho=rho)
        lines.append(f"H-080 {crit}: {v}  alpha*={astar:g}  " + "  ".join(
            f"{k}: rho {x['mean']:.2f} [{x['lo']:.2f},{x['hi']:.2f}] n{x['n']} cos {x['cos']:.2f} mapR2 {x['map_r2']:.2f}"
            for k, x in rho.items()))
    m3a = {}
    for c in "AB":
        ks = [k for k in M if k.startswith(c) and k in use]
        for crit in ("size", "pos"):
            diffs = [M[k][f"dose:{crit}|{pkey}|1"] - M[k][f"rand:{crit}|{pkey}|1"] for k in ks]
            m3a[f"{c}|{crit}"] = dict(n_pass=int(sum(x >= 0.4 for x in diffs)), n=len(diffs), diffs=[round(x, 3) for x in diffs])
    out["m3a"] = dict(cells=m3a, passes=bool(all(v["n_pass"] >= min(4, v["n"]) and v["n"] >= 4 for v in m3a.values())))
    lines.append(f"M3-a: passes={out['m3a']['passes']}  " + "; ".join(f"{k} {v['n_pass']}/{v['n']} {v['diffs']}" for k, v in m3a.items()))
    tr = [M[k]["mag_r2"] for k in M if k[0] in "AB" and k in use]
    rd = [M[k]["mag_r2"] for k in M if k.startswith("rand")]
    out["m3b"] = dict(trained=tr, rand=rd, passes=bool(tr and min(tr) >= 0.5 and max(rd) <= 0.2))
    lines.append(f"M3-b: passes={out['m3b']['passes']}  trained {[round(x, 2) for x in tr]}  rand {[round(x, 2) for x in rd]}")
    # exploratory descriptives (no prediction)
    for k, v in M.items():
        lines.append(f"  {k}: " + " ".join(f"{q}={v[q]:.2f}" for q in sorted(v) if q.startswith(("x1:", "xfull:", "cross:", "sham:"))
                                          and ("|p4" in q or "|p1" in q)))
    json.dump(out, open(os.path.join(run, "score.json"), "w"), indent=1)
    open(os.path.join(run, "score.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:])
