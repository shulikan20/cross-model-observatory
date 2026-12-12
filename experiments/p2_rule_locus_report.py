"""Summarise p2-rule-locus runs: per model x rule, layer x group tables of the full patch (alpha=1)
against its controls, dose-response curves, and the noise floor (sham + 'pre' positions).

specific effect = E(alpha=1) - max(E(randdir), E(noise)): what the clean state does beyond generic damage.
Writes runs/p2-rule-locus/summary.json and runs/views/rule_locus.json (UI heatmaps).

    python3 -m experiments.p2_rule_locus_report
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN = os.path.join(ROOT, "runs", "p2-rule-locus")
GROUPS = ("diff", "rule_rest", "query", "last")


def load(path):
    d = json.load(open(path))
    return d


def per_rule(d):
    used = [r for r in d["items"] if r["used"]]
    keys = sorted(set(r["key"] for r in d["items"]))
    out = {}
    for key in keys:
        R = [r for r in used if r["key"] == key]
        n_tot = sum(r["key"] == key for r in d["items"])
        if not R:
            out[key] = dict(n_used=0, n_total=n_tot)
            continue
        layers = R[0]["layers"]
        cell = defaultdict(list)
        for r in R:
            for k, v in r["eff_grp"].items():
                l, g, t = k.split("|")
                t = "randdir" if t.startswith("randdir") else "noise" if t.startswith("noise") else t
                cell[(int(l), g, t)].append(v)
        m = lambda l, g, t: float(np.mean(cell[(l, g, t)])) if cell.get((l, g, t)) else None  # noqa: E731
        table = {}
        for l in layers:
            for g in GROUPS:
                a1, rd, nz = m(l, g, "alpha1"), m(l, g, "randdir"), m(l, g, "noise")
                if a1 is None:
                    continue
                table[f"{l}|{g}"] = dict(
                    alpha1=a1, randdir=rd, noise=nz, sham=m(l, g, "alpha0"),
                    specific=a1 - max(rd, nz),
                    dose={t: m(l, g, t) for t in ("alpha0", "alpha0.25", "alpha0.5", "alpha1", "alpha1.5", "alpha2")},
                    se=float(np.std(cell[(l, g, "alpha1")]) / np.sqrt(len(cell[(l, g, "alpha1")]))))
        floor = [abs(v) for r in R for li, row in enumerate(r["eff_pos"])
                 for v, g in zip(row, r["groups"]) if g == "pre"]
        sham = [abs(v) for (l, g, t), vs in cell.items() if t == "alpha0" for v in vs]
        out[key] = dict(n_used=len(R), n_total=n_tot, layers=layers, table=table,
                        noise_floor=dict(pre_p95=float(np.percentile(floor, 95)) if floor else None,
                                         sham_p95=float(np.percentile(sham, 95)) if sham else None),
                        gap_median=float(np.median([r["gap"] for r in R])))
    return out


def main():
    summ, view = {}, {"kind": "heatmaps", "title": "Rule localisation: specific effect (alpha=1 minus max control)",
                      "panels": []}
    for p in sorted(glob.glob(os.path.join(RUN, "*.json"))):
        if os.path.basename(p) in ("summary.json",):
            continue
        d = load(p)
        name = d["model"]
        summ[name] = per_rule(d)
        for key, s in summ[name].items():
            if not s.get("n_used"):
                continue
            Z = [[s["table"].get(f"{l}|{g}", {}).get("specific") for l in s["layers"]] for g in GROUPS]
            view["panels"].append(dict(title=f"{name} · {key} (n={s['n_used']})", x=[str(l) for l in s["layers"]],
                                       y=list(GROUPS), z=Z, xlabel="layer", ylabel="position group"))
    json.dump(summ, open(os.path.join(RUN, "summary.json"), "w"), indent=1)
    os.makedirs(os.path.join(ROOT, "runs", "views"), exist_ok=True)
    json.dump(view, open(os.path.join(ROOT, "runs", "views", "rule_locus.json"), "w"))
    for name, rules in summ.items():
        for key, s in rules.items():
            if not s.get("n_used"):
                print(f"{name:12s} {key:18s} used 0/{s['n_total']}")
                continue
            best = max(s["table"].items(), key=lambda kv: kv[1]["specific"])
            print(f"{name:12s} {key:18s} used {s['n_used']}/{s['n_total']} gap~{s['gap_median']:.1f} "
                  f"floor {s['noise_floor']['pre_p95']:.3f}/{s['noise_floor']['sham_p95']:.3f} "
                  f"best {best[0]} a1 {best[1]['alpha1']:.2f} rd {best[1]['randdir']:.2f} nz {best[1]['noise']:.2f}")
            for g in GROUPS:
                row = " ".join(f"{s['table'][f'{l}|{g}']['specific']:+.2f}" if f"{l}|{g}" in s["table"] else "  .  "
                               for l in s["layers"])
                print(f"    {g:10s} {row}")


if __name__ == "__main__":
    main()
