"""Tables for p2-rule-transplant runs: per recipient x donor x rule family, effect by layer pair and
position group for alpha in {0, 0.5, 1, 2, 4} against controls (random rotation, noise, shuffled fit),
plus the structured-data comparator. Writes runs/views/rule_transplant.json (heatmaps for the Atlas).

    python3 -m experiments.p2_rule_transplant_report [run_dir ...]
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main(dirs):
    view = {"kind": "heatmaps", "title": "Rule transplant: effect at alpha=1 minus max(control); rows = position group",
            "panels": []}
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.json"))):
            R = json.load(open(p))
            if "recipient" not in R:
                continue
            S = R["summary"]
            B = R["recipient"]
            rules = sorted(set(k.split("|")[0] for k in S))
            for rule in rules:
                st = S.get(f"{rule}|structured")
                print(f"\n== recipient {B} · {rule}" + (f" · structured-data E={st['mean']:.2f}±{st['se']:.2f}" if st else ""))
                cells = defaultdict(dict)
                for k, v in S.items():
                    parts = k.split("|")
                    if parts[0] != rule or len(parts) != 5:
                        continue
                    _, A, lay, g, vn = parts
                    cells[(A, lay, g)][vn] = v
                donors = sorted(set(a for a, _, _ in cells))
                for A in donors:
                    lays = sorted(set(l for a, l, _ in cells if a == A), key=lambda s: int(s.split("->")[0]))
                    print(f"  donor {A}")
                    for g in ("diffw", "restw", "both"):
                        row = []
                        z = []
                        for l in lays:
                            c = cells.get((A, l, g), {})
                            if not c:
                                continue
                            ctrl = max(c.get("randrot", {}).get("mean", 0), c.get("noise", {}).get("mean", 0),
                                       c.get("shuffit", {}).get("mean", 0))
                            a1 = c.get("a1", {}).get("mean", float("nan"))
                            a2 = c.get("a2", {}).get("mean", float("nan"))
                            row.append(f"{l:>7s} a1 {a1:+.2f} a2 {a2:+.2f} ctl {ctrl:+.2f}")
                            z.append(a1 - ctrl)
                        print(f"    {g:6s} " + " | ".join(row))
                    view["panels"].append(dict(
                        title=f"{A} -> {B} · {rule}", x=lays, y=["diffw", "restw", "both"], xlabel="layer A->B",
                        ylabel="positions",
                        z=[[(cells[(A, l, g)]["a1"]["mean"] - max(cells[(A, l, g)].get(c, {"mean": 0})["mean"]
                                                                  for c in ("randrot", "noise", "shuffit")))
                            if (A, l, g) in cells and "a1" in cells[(A, l, g)] else None for l in lays]
                           for g in ("diffw", "restw", "both")]))
    os.makedirs(os.path.join(ROOT, "runs", "views"), exist_ok=True)
    json.dump(view, open(os.path.join(ROOT, "runs", "views", "rule_transplant.json"), "w"))


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(glob.glob(os.path.join(ROOT, "runs", "p2-rule-transplant*"))))
