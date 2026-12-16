"""XS-1 scoring (docs/r1_protocol.md; FINDINGS 2026-12-16 XS-1 pre-registration).

  python3 experiments/p2_xs1_score.py select runs/p2-xs1-val      -> per (B, A) donor fraction with max mean E (maxmin, a=1)
  python3 experiments/p2_xs1_score.py classify runs/p2-xs1-test   -> per ordered pair x target classification

Classification at alpha = 1 (protocol section 4). Paired bootstrap over items (10,000). Random-init baseline for a
pair (A, B) = the 3 random-init seeds of A's architecture, two-level bootstrap (seeds, then items).
"""
import json, os, sys
import numpy as np

FRACS = [0.5, 0.625, 0.75, 0.875]
SPEC, GEN = [0.1, 0.2, 0.3], [0.4, 0.5, 0.6]
NB = 10000


def load(run):
    out = {}
    for f in sorted(os.listdir(run)):
        if f.startswith("B_") and f.endswith(".json"):
            d = json.load(open(os.path.join(run, f)))
            out[d["B"]] = d
    return out


def layers_of(rows, A):
    return sorted({int(k.split("|")[1]) for r in rows for k in r if k.startswith(f"code:{A}|")})


def targets(run):
    """(primary, consistency) targets from the run's config (XS-1 default maxmin, mm2)."""
    import yaml
    c = os.path.join(run, "config.yaml")
    t = yaml.safe_load(open(c)).get("targets", ["maxmin", "mm2"]) if os.path.exists(c) else ["maxmin", "mm2"]
    return t[0], t[1]


def select(run):
    P, _ = targets(run)
    sel = {}
    for B, d in load(run).items():
        rows = [r for r in d["rows"] if r["used"] and r["target"] == P]
        donors = sorted({k.split(":", 1)[1].rsplit("|", 2)[0] for r in rows for k in r if k.startswith("code:")})
        sel[B] = {}
        for A in donors:
            ls = layers_of(rows, A)
            means = [np.mean([r[f"code:{A}|{l}|1"] for r in rows]) for l in ls]
            sel[B][A] = dict(frac=FRACS[int(np.argmax(means))], layer=ls[int(np.argmax(means))],
                             means={str(l): round(float(m), 3) for l, m in zip(ls, means)})
    return sel


def classify(run):
    out = {}
    rng = np.random.default_rng(0)
    for B, d in load(run).items():
        for t in targets(run):
            R = [r for r in d["rows"] if r["used"] and r["target"] == t]
            if not R:
                continue
            n = len(R)
            col = lambda k: np.array([r[k] for r in R])  # noqa: E731
            keys = {k.rsplit("|", 1)[0] for r in R for k in r if k.startswith("code:")}
            trained = sorted({k.split(":", 1)[1].rsplit("|", 1)[0] for k in keys if not k.split(":", 1)[1].startswith("rand")})
            own = col("own|1"); rdir = np.mean([col(f"rand{j}|1") for j in range(3)], 0)
            for A in trained:
                la = [k for k in keys if k.startswith(f"code:{A}|")][0].rsplit("|", 1)[1]
                arch = A
                rseeds = sorted({k.split(":", 1)[1] for k in keys if k.split(":", 1)[1].startswith("rand") and k.split(":", 1)[1].split(":")[1].split("|")[0] == arch})
                Etr = col(f"code:{A}|{la}|1")
                base = {"other": col(f"other:{A}|{la}|1"), "shuf": col(f"shuf:{A}|{la}|1"), "randdir": rdir}
                rmat = np.stack([col(f"code:{s}|1") for s in rseeds])  # seeds x items
                # bootstrap
                bi = rng.integers(0, n, (NB, n)); bs = rng.integers(0, len(rseeds), (NB, len(rseeds)))
                Etr_b = Etr[bi].mean(1)
                rand_b = np.stack([rmat[bs[i]][:, bi[i]].mean() for i in range(NB)])
                B_b = {k: v[bi].mean(1) for k, v in base.items()}; B_b["randinit"] = rand_b
                pt = {k: float(v.mean()) for k, v in base.items()}; pt["randinit"] = float(rmat.mean())
                ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
                res = dict(B=B, A=A, target=t, n=n, layer_a=int(la), E_trained=float(Etr.mean()), E_trained_ci=ci(Etr_b),
                           E_own=float(own.mean()), E_own_ci=ci(own[bi].mean(1)), baselines=pt,
                           diff_ci={k: ci(Etr_b - v) for k, v in B_b.items()},
                           ratio={k: float(pt[k] / Etr.mean()) if Etr.mean() != 0 else None for k in pt},
                           ratio_ci={k: ci(v / np.where(Etr_b == 0, np.nan, Etr_b)) for k, v in B_b.items()})
                strongest = max(pt.values()) / Etr.mean() if Etr.mean() > 0 else np.inf
                diffs_ok = all(res["diff_ci"][k][0] > 0 for k in B_b)
                grid = {}
                for s in SPEC:
                    for g in GEN:
                        if res["E_trained_ci"][0] > 0 and diffs_ok and strongest <= s:
                            c = "trained-specific"
                        elif Etr.mean() > 0 and strongest >= g:
                            c = "apparent"
                        elif res["E_own_ci"][0] >= 0.25 and res["E_trained_ci"][0] <= 0 <= res["E_trained_ci"][1]:
                            c = "private"
                        else:
                            c = "intermediate"
                        grid[f"{s}/{g}"] = c
                cls = set(grid.values())
                res["grid"] = grid
                res["class"] = (cls.pop() + " (robust)") if len(cls) == 1 else "threshold-dependent: " + ", ".join(sorted(set(grid.values())))
                res["strongest_ratio"] = float(strongest)
                out[f"{A}->{B}|{t}"] = res
    return out


def verdict(res, run=None):
    P, C = targets(run) if run else ("maxmin", "mm2")
    pairs = lambda t, f: sum(f(v) for k, v in res.items() if v["target"] == t)  # noqa: E731
    rob = pairs(P, lambda v: v["class"] == "trained-specific (robust)")
    con = pairs(C, lambda v: "trained-specific" in v["class"])
    app = pairs(P, lambda v: "apparent" in v["class"])
    prv = pairs(P, lambda v: "private" in v["class"])
    n = pairs(P, lambda v: True)
    # key names kept from XS-1 (maxmin = primary target, mm2 = consistency target); same thresholds for XS-2
    return dict(n_pairs=n, primary=P, consistency=C, robust_specific_maxmin=rob, specific_mm2=con, apparent_maxmin=app,
                private_maxmin=prv, XS1a=bool(rob >= 4 and con >= 3), XS1b=bool(app >= 3), XS1c=bool(prv >= 3))

if __name__ == "__main__":
    mode, run = sys.argv[1], sys.argv[2]
    if mode == "select":
        s = select(run); txt = json.dumps(s, indent=1)
        open(os.path.join(run, "selection.json"), "w").write(txt); print(txt)
    else:
        r = classify(run); v = verdict(r, run)
        open(os.path.join(run, "score.json"), "w").write(json.dumps(dict(verdict=v, pairs=r), indent=1))
        for k, x in r.items():
            print(f"{k:28s} E={x['E_trained']:+.2f} {np.round(x['E_trained_ci'], 2)} own={x['E_own']:.2f} "
                  f"base={ {b: round(y, 2) for b, y in x['baselines'].items()} } -> {x['class']}")
        print(json.dumps(v, indent=1))
