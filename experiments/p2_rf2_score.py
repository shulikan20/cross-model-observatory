"""Scorer for RF-2 (FINDINGS 2026-12-15 "Pre-registration: RF-2"). Writes runs/p2-rf2/score.json and score.txt."""
import json
import os
import re

import numpy as np

from lab.data.rules import ANIMAL_TIERS

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
import sys
RUN = os.path.join(ROOT, "runs", sys.argv[1] if len(sys.argv) > 1 else "p2-rf2")
RANK = {w: i for i, t in enumerate(ANIMAL_TIERS) for w in t}
F = "0.75"


def first_higher(T, item):
    """+1 if the first candidate ranks higher on the context's order, -1 if lower, 0 if tied."""
    rule, q = item.split("||")
    x, y = re.match(r" So (\S+) \S+ (\S+) =", q).groups()
    if T.startswith("nm_"):
        u, v = map(int, re.match(r"\w+ has (\d+) coins and \w+ has (\d+) coins", rule).groups())
    elif T.startswith("an_"):
        u, v = RANK[x], RANK[y]
    else:
        u, v = int(x), int(y)
    return int(np.sign(u - v))


def med(xs):
    return float(np.median(xs)) if len(xs) else float("nan")


def main():
    out, lines = {}, []
    for fn in sorted(os.listdir(RUN)):
        if not fn.endswith(".json") or fn.startswith(("config", "results", "score")):
            continue
        d = json.load(open(os.path.join(RUN, fn))); m = d["model"]
        by = {}
        for r in d["rows"]:
            by.setdefault(r["target"], []).append(r)
        res = {}
        for T, rows in by.items():
            used = [r for r in rows if r["used"]]
            own1 = med([r[f"own|{F}|1"] for r in used]) if used else float("nan")
            elig = len(used) >= 5 and own1 >= 0.3
            srcs = sorted({k.split("|")[0] for r in used for k in r if k.count("|") == 2})
            e = dict(n_used=len(used), n=len(rows), own1=own1, eligible=bool(elig), src={})
            # POST-HOC (added 2026-12-15 after seeing qwen1.5b, flagged in FINDINGS): competence by operand order.
            # For criterion targets, a gate passed only on one order means the model may be answering by position.
            oc = {o: sum(first_higher(T, r["item"]) == o for r in used) for o in (1, -1)}
            oa = {o: sum(first_higher(T, r["item"]) == o for r in rows) for o in (1, -1)}
            e["order_used"] = {"hi_first": f"{oc[1]}/{oa[1]}", "hi_second": f"{oc[-1]}/{oa[-1]}"}
            e["order_balanced"] = bool(min(oc.values()) >= 3) if T in ("maxmin", "nm_more", "an_big", "mm2") else None
            for s in srcs:
                ks = [k for k in used[0] if k.startswith(s + "|")]
                dose = {k.split("|")[2]: med([r[k] for r in used]) for k in ks}
                split = {}
                for o, nm in ((1, "hi_first"), (-1, "hi_second"), (0, "tie")):
                    xs = [r[f"{s}|{F}|1"] for r in used if first_higher(T, r["item"]) == o]
                    if xs:
                        split[nm] = dict(n=len(xs), med=med(xs))
                e["src"][s] = dict(dose=dose, ratio=(dose["1"] / own1 if own1 else float("nan")), split=split)
            res[T] = e
        out[m] = dict(targets=res, geo=d.get("geo", {}))
    el = lambda m, *Ts: all(out[m]["targets"].get(T, {}).get("eligible") for T in Ts)  # noqa: E731
    R = lambda m, s, T: out[m]["targets"][T]["src"][s]["ratio"]  # noqa: E731
    E1 = lambda m, s, T: out[m]["targets"][T]["src"][s]["dose"]["1"]  # noqa: E731

    def sp(m, s, T, k):
        return out[m]["targets"][T]["src"][s]["split"].get(k, {}).get("med", float("nan"))

    def test(name, Ts, cond, frac):
        ms = [m for m in out if el(m, *Ts)]
        ok = [m for m in ms if cond(m)]
        need = int(np.ceil(frac * len(ms))) if ms else 1
        verdict = "ineligible" if not ms else ("met" if len(ok) >= need else "not met")
        return dict(eligible=ms, passing=ok, need=need, verdict=verdict)
    tests = {
        "P1_mm2": test("P1", ["maxmin", "mm2"], lambda m: R(m, "maxmin", "mm2") >= 0.5, 2 / 3),
        "P1_fs2": test("P1", ["firstsec", "fs2"], lambda m: R(m, "firstsec", "fs2") >= 0.5, 2 / 3),
        "P2": test("P2", ["maxmin", "nm_more"], lambda m: R(m, "maxmin", "nm_more") >= 0.5, 0.5),
        "P3": test("P3", ["maxmin", "an_big"], lambda m: R(m, "maxmin", "an_big") >= 0.5, 0.5),
        "P4": test("P4", ["firstsec", "nm_first", "an_first"],
                   lambda m: R(m, "firstsec", "nm_first") >= 0.5 and R(m, "firstsec", "an_first") >= 0.5, 0.5),
        "P6": test("P6", ["maxmin", "nm_more", "firstsec", "nm_ftie"],
                   lambda m: abs(E1(m, "maxmin", "nm_ftie")) <= 0.15 and abs(E1(m, "nm_more", "nm_ftie")) <= 0.15
                   and R(m, "firstsec", "nm_ftie") >= 0.5, 0.5),
        "P6_kill": test("P6k", ["maxmin", "nm_ftie"], lambda m: abs(E1(m, "maxmin", "nm_ftie")) >= 0.3, 0.5),
        "P7": test("P7", ["maxmin", "nm_first"],
                   lambda m: sp(m, "maxmin", "nm_first", "hi_first") - sp(m, "maxmin", "nm_first", "hi_second") >= 0.5, 0.5),
    }
    if os.path.basename(RUN) == "p2-rf2-test":  # H-071 criteria (FINDINGS 2026-12-15 "Pre-registration: H-071")
        bal = lambda m, *Ts: el(m, *Ts) and all(out[m]["targets"][T]["order_balanced"] is not False for T in Ts)  # noqa: E731

        def t2(Ts, cond, frac):
            ms = [m for m in out if bal(m, *Ts)]
            ok = [m for m in ms if cond(m)]
            need = int(np.ceil(frac * len(ms))) if ms else 1
            return dict(eligible=ms, passing=ok, need=need,
                        verdict="ineligible" if len(ms) < 2 else ("met" if len(ok) >= need else "not met"))
        tests = {
            "C1": t2(["maxmin", "mm2"], lambda m: R(m, "maxmin", "mm2") >= 0.5, 3 / 4),
            "C2": t2(["maxmin", "an_big", "mm2"], lambda m: R(m, "maxmin", "an_big") >= 0.5 and R(m, "an_big", "mm2") >= 0.5, 2 / 3),
            "C3": t2(["maxmin", "firstsec", "nm_ftie"], lambda m: abs(E1(m, "maxmin", "nm_ftie")) <= 0.15 and E1(m, "firstsec", "nm_ftie") >= 0.2, 2 / 3),
            "C4": t2(["maxmin", "nm_first"], lambda m: abs(sp(m, "maxmin", "nm_first", "hi_first")) <= 0.15 and abs(sp(m, "maxmin", "nm_first", "hi_second")) <= 0.15, 2 / 3),
            "C5": t2(["firstsec", "mm2"], lambda m: sp(m, "firstsec", "mm2", "hi_first") - sp(m, "firstsec", "mm2", "hi_second") >= 0.5, 3 / 4),
            "kill_ties": t2(["maxmin", "nm_ftie"], lambda m: abs(E1(m, "maxmin", "nm_ftie")) >= 0.3, 0),
            "kill_size": t2(["maxmin", "an_big", "mm2"], lambda m: R(m, "maxmin", "an_big") < 0.2 or R(m, "an_big", "mm2") < 0.2, 0),
        }
        kill = len(tests["kill_ties"]["passing"]) >= 2 or len(tests["kill_size"]["passing"]) >= 2
        allmet = all(tests[c]["verdict"] == "met" for c in ("C1", "C2", "C3", "C4", "C5"))
        tests["H-071"] = dict(verdict="killed" if kill else ("confirmed" if allmet else "partial"))
    for T in (() if os.path.basename(RUN) == "p2-rf2-test" else ("nm_more", "an_big", "mm2")):
        tests[f"P5_{T}"] = test("P5", ["firstsec", T],
                                lambda m, T=T: sp(m, "firstsec", T, "hi_first") - sp(m, "firstsec", T, "hi_second") >= 0.5, 0.5)
    ctrl = {}
    for m in out:
        for T, e in out[m]["targets"].items():
            if not e["eligible"]:
                continue
            bad = [f"rand@{a}" for a, v in e["src"].get("rand", {}).get("dose", {}).items() if abs(v) > 0.15]
            bad += [f"opswap@{a}" for a, v in e["src"].get("opswap", {}).get("dose", {}).items() if a in ("0.5", "1") and abs(v) > 0.15]
            if bad:
                ctrl[f"{m}/{T}"] = bad
    json.dump(dict(per_model=out, tests=tests, control_failures=ctrl), open(os.path.join(RUN, "score.json"), "w"), indent=1)
    for m in out:
        lines.append(f"== {m}")
        for T, e in out[m]["targets"].items():
            lines.append(f"  {T:9s} used {e['n_used']:2d}/{e['n']:2d} own1 {e['own1']:+.2f} {'ELIG' if e['eligible'] else 'inelig'}"
                         + (f"  [post-hoc order competence {e['order_used']} balanced={e['order_balanced']}]" if e["order_balanced"] is not None else ""))
            if not e["eligible"]:
                continue
            for s, v in e["src"].items():
                dz = " ".join(f"{a}:{x:+.2f}" for a, x in sorted(v["dose"].items(), key=lambda t: float(t[0])))
                sl = " ".join(f"{k}({x['n']}):{x['med']:+.2f}" for k, x in v["split"].items())
                lines.append(f"     {s:9s} {dz}  ratio {v['ratio']:+.2f}  | {sl}")
    lines.append("== tests")
    for k, v in tests.items():
        lines.append(f"  {k:12s} {v['verdict']:10s} passing {v.get('passing')} of eligible {v.get('eligible')} (need {v.get('need')})")
    lines.append(f"== control failures: {ctrl}")
    open(os.path.join(RUN, "score.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
