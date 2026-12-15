"""Score SS-2 (FINDINGS pre-registration "SS-2"). Usage: python -m experiments.p2_ss2_score [run_name]

Competence screen identical to SS-1 (>= 80% used, >= 5 used, size targets order-balanced); the operand-order flag
('first') is taken from the SS-1 rows of the same val item.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SIZE, POS = ["maxmin", "mm2"], ["firstsec", "fs2", "nm_first"]


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "p2-ss2"
    run = os.path.join(ROOT, "runs", name)
    out, lines = {}, []
    for fn in sorted(os.listdir(run)):
        if not fn.endswith(".json") or fn.startswith("score"):
            continue
        d = json.load(open(os.path.join(run, fn)))
        m, rows = d["model"], d["rows"]
        if all("first" in r for r in rows):
            first = {r["item"]: r["first"] for r in rows}
        else:  # the val run predates the in-run flag: take it from SS-1 (same items)
            first = {r["item"]: r.get("first") for r in json.load(open(os.path.join(ROOT, "runs", "p2-ss1", fn)))["rows"]}
        gs = list(d["late_layers"])
        lines.append(f"== {m}  late layers {d['late_layers']}")
        res = {}
        for T in sorted({r["target"] for r in rows}):
            R = [r for r in rows if r["target"] == T]
            U = [r for r in R if r["used"] and first.get(r["item"]) is not None]
            ok = len(R) > 0 and len(U) / len(R) >= 0.8 and len(U) >= 5
            if T in SIZE:
                ok = ok and sum(first[r["item"]] for r in U) >= 3 and sum(not first[r["item"]] for r in U) >= 3
            if not ok:
                lines.append(f"  {T:9s} competent=False used {len(U)}/{len(R)}"); continue
            mean = lambda k: float(np.mean([r[k] for r in U]))  # noqa: E731
            pt = mean("patch")
            rm = lambda rnd, x: (rnd - mean(x)) / pt  # noqa: E731
            e = dict(patch=pt)
            for g in gs:
                pr = float(np.mean([mean(f"prand:{g}_{j}") for j in range(3)]))
                ur = float(np.mean([mean(f"purand:{g}_{j}") for j in range(3)]))
                e[g] = dict(F=mean(f"rnf:{g}") / pt, O=mean(f"rf:{g}") / pt, pd=rm(pr, f"pd:{g}"), pdx=rm(pr, f"pdx:{g}"),
                            pu=rm(ur, f"pu:{g}"), pu2=rm(ur, f"pu2:{g}"), purand=(pt - ur) / pt, prand=(pt - pr) / pt,
                            dnorm=mean(f"dnorm:{g}"), dcos=mean(f"dcos:{g}"), ucos=mean(f"ucos:{g}"))
            for k in (1, 4, 16):
                kr = float(np.mean([mean(f"pkrand:{k}_{j}") for j in range(3)]))
                e[f"pk{k}"] = rm(kr, f"pk:{k}")
            res[T] = e
            lines.append(f"  {T:9s} competent=True used {len(U)}/{len(R)}  patch {pt:+.2f}  pk1/4/16 "
                         f"{e['pk1']:+.2f} {e['pk4']:+.2f} {e['pk16']:+.2f}")
            for g in gs:
                lines.append("     @" + g + " " + " ".join(f"{k} {v:+.2f}" for k, v in e[g].items()))
        tests = {}
        for g in gs:
            c = list(res)
            tests[f"P1@{g}"] = bool(c) and all(res[T][g]["F"] >= 0.8 and res[T][g]["O"] <= 0.15 for T in c)
            tests[f"P2@{g}"] = bool(c) and all(res[T][g]["pdx"] <= 0.15 for T in c)
            tests[f"revive@{g}"] = (any(res[T][g]["pdx"] >= 0.5 for T in c if T in SIZE)
                                    and any(res[T][g]["pdx"] >= 0.5 for T in c if T in POS))
        c = list(res)
        g0, g9 = gs[0], gs[-1]
        p3 = [T for T in c if res[T][g9]["pu2"] >= 0.25 and res[T][g9]["pu2"] > res[T][g0]["pu2"]]
        tests["P3"] = len(p3) > len(c) / 2 and all(res[T][g9]["purand"] <= 0.05 for T in c)
        tests["P3_targets"] = p3
        tests["P4"] = all(res[T]["pk16"] < 0.6 for T in c if T in SIZE)
        tests["kill_O"] = any(res[T]["0.85"]["O"] >= 0.5 for T in c) if "0.85" in gs else None
        tests["kill_pu2"] = all(res[T][g9]["pu2"] <= 0.05 for T in c)
        lines.append("  tests " + json.dumps(tests))
        out[m] = dict(targets=res, tests=tests)
    nm = len(out)
    agg = dict(
        P1_085_095=sum(o["tests"].get("P1@0.85", False) and o["tests"].get("P1@0.95", False) for o in out.values()),
        P2_all=all(all(v for k, v in o["tests"].items() if k.startswith("P2@")) for o in out.values()),
        P3=sum(o["tests"]["P3"] for o in out.values()),
        P4=sum(o["tests"]["P4"] for o in out.values()),
        kill_O=sum(bool(o["tests"]["kill_O"]) for o in out.values()),
        kill_pu2=sum(o["tests"]["kill_pu2"] for o in out.values()),
        revive=sum(any(v for k, v in o["tests"].items() if k.startswith("revive")) for o in out.values()), n=nm)
    sup = agg["P1_085_095"] >= 2 and agg["P3"] >= 2 and agg["P2_all"]
    ref = agg["kill_O"] >= 2 or agg["kill_pu2"] >= 2
    agg["H076"] = "refuted" if ref else ("supported" if sup else "partial")
    if name.endswith("-test"):  # H-077 confirmatory criteria (FINDINGS pre-registration "H-077")
        c = {}
        for m_, o in out.items():
            R = o["targets"]; sz = [T for T in R if T in SIZE]
            c[m_] = dict(
                C1=all(R[T][g]["pdx"] <= 0.15 for T in R for g in ("0.8", "0.85", "0.95")),
                C2=len(sz) == 2 and all(R[T]["0.95"]["pu2"] >= 0.2 and R[T]["0.95"]["purand"] <= 0.05 for T in sz),
                C3=len(sz) == 2 and all(R[T]["0.8"]["ucos"] < R[T]["0.95"]["ucos"] and R[T]["0.8"]["pu2"] <= 0.1 for T in sz),
                C4=len(sz) == 2 and all(R[T]["0.95"]["F"] >= 0.8 for T in sz),
                kill_pdx=any(R[T][g]["pdx"] >= 0.3 for T in sz for g in ("0.8", "0.85", "0.95")),
                kill_pu2=len(sz) == 2 and all(R[T]["0.95"]["pu2"] < 0.1 for T in sz))
        cnt = {k: sum(v[k] for v in c.values()) for k in ("C1", "C2", "C3", "C4", "kill_pdx", "kill_pu2")}
        met = all(cnt[k] >= 2 for k in ("C1", "C2", "C3", "C4"))
        kill = cnt["kill_pdx"] >= 2 or cnt["kill_pu2"] >= 2
        agg["H077"] = dict(per_model=c, counts=cnt, verdict="refuted" if kill else ("confirmed" if met else "partial"))
    lines.append("== aggregate " + json.dumps(agg))
    out["aggregate"] = agg
    json.dump(out, open(os.path.join(run, "score.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    open(os.path.join(run, "score.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
