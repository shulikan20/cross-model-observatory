"""Score SS-1 (FINDINGS pre-registration "SS-1"). Usage: python -m experiments.p2_ss1_score [run_name]"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SIZE, POS = ["maxmin", "mm2"], ["firstsec", "fs2", "nm_first"]


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "p2-ss1"
    run = os.path.join(ROOT, "runs", name)
    out, lines = {}, []
    for fn in sorted(os.listdir(run)):
        if not fn.endswith(".json") or fn.startswith("score"):
            continue
        d = json.load(open(os.path.join(run, fn)))
        m, rows = d["model"], d["rows"]
        lines.append(f"== {m}  late layers {d['late_layers']}")
        res = {}
        for T in sorted({r["target"] for r in rows}):
            R = [r for r in rows if r["target"] == T]
            U = [r for r in R if r["used"] and r.get("first") is not None]
            ok = len(R) > 0 and len(U) / len(R) >= 0.8 and len(U) >= 5
            if T in SIZE:
                ok = ok and sum(r["first"] for r in U) >= 3 and sum(not r["first"] for r in U) >= 3
            lines.append(f"  {T:9s} competent={ok} used {len(U)}/{len(R)}")
            if not ok:
                continue
            med = lambda k: float(np.median([r[k] for r in U]))  # noqa: E731
            cross = "firstsec" if T in SIZE else "maxmin"
            tr = dict()
            for g in d["late_layers"]:
                rnd1 = [f"rand1_{j}" for j in range(3)]; rnd3 = [f"rand3_{j}" for j in range(3)]
                e = {"clean_pool1": med(f"late:{g}|pool1"), "clean_pool3": med(f"late:{g}|pool3"),
                     "clean_rand3": float(np.median([med(f"late:{g}|{b}") for b in rnd3]))}
                for src in ("own", cross):
                    pk = f"patch:{src}"
                    if pk not in U[0]:
                        continue
                    base = med(pk)
                    e[f"{src}_patch"] = base
                    for b in ("pool1", "pool3") + tuple(f"fam:{x}" for x in SIZE + POS if f"med:{src}|{g}|fam:{x}" in U[0]):
                        e[f"{src}_med_{b}"] = med(f"med:{src}|{g}|{b}")
                    e[f"{src}_med_rand1"] = float(np.median([med(f"med:{src}|{g}|{b}") for b in rnd1]))
                    e[f"{src}_med_rand3"] = float(np.median([med(f"med:{src}|{g}|{b}") for b in rnd3]))
                    # fraction of the patch effect removed by the late ablation, beyond random rank-matched
                    for kk in ("pool1", "pool3"):
                        rr = e[f"{src}_med_rand{kk[-1]}"]
                        e[f"{src}_removed_{kk}"] = (rr - e[f"{src}_med_{kk}"]) / base if abs(base) > 0.1 else None
                for be in (0.05, 0.1, 0.2):
                    e[f"dose_pool1_{be:g}"] = med(f"dose:{g}|pool1|{be:g}")
                    e[f"dose_rand_{be:g}"] = float(np.median([med(f"dose:{g}|rand1_{j}|{be:g}") for j in range(3)]))
                tr[g] = e
                lines.append(f"     @{g} " + " ".join(f"{k} {v:+.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in e.items()))
            res[T] = tr
        res["geo"] = d["geo"]
        out[m] = res
    # pre-registered tests
    t = {}
    for m, res in out.items():
        per = {}
        for g in ("0.85", "0.95"):
            sz = [T for T in SIZE if T in res and g in res[T]]
            ps = [T for T in POS if T in res and g in res[T]]
            if not sz or not ps:
                continue

            def ok_clean(T, kk):
                return res[T][g][f"clean_{kk}"] >= 0.5

            for kk in ("pool1", "pool3"):
                rem = {T: res[T][g].get(f"own_removed_{kk}") for T in sz + ps}
                valid = all(ok_clean(T, kk) for T in sz + ps) and all(v is not None for v in rem.values())
                both = valid and all(rem[T] >= 0.5 for T in sz) and all(rem[T] >= 0.5 for T in ps)
                one = valid and (all(rem[T] >= 0.5 for T in sz) != all(rem[T] >= 0.5 for T in ps)) and \
                    (all(rem[T] <= 0.2 for T in sz) or all(rem[T] <= 0.2 for T in ps))
                dose_both = all(res[T][g]["dose_pool1_0.1"] > max(2 * abs(res[T][g]["dose_rand_0.1"]), 0.2) for T in sz + ps)
                per[f"{g}|{kk}"] = dict(valid=valid, removed=rem, shared=bool(both and dose_both), parallel=bool(one),
                                        dose_both=bool(dose_both), damage=not valid)
        t[m] = per
    lines.append("== tests")
    for m, v in t.items():
        for k, e in v.items():
            lines.append(f"  {m} {k}: {json.dumps(e, default=str)}")
    nshared = sum(any(e["shared"] for e in v.values()) for v in t.values())
    npar = sum(any(e["parallel"] for e in v.values()) for v in t.values())
    lines.append(f"  models with a shared-stage pass: {nshared}; with a parallel-routes pass: {npar}; of {len(t)}")
    out["tests"] = t
    json.dump(out, open(os.path.join(run, "score.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    open(os.path.join(run, "score.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
