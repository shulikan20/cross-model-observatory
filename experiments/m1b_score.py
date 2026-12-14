"""Score M1b (FINDINGS 2026-12-14 M1b expectations B0-B3; written before results)."""
import glob, json, os, sys
import numpy as np
from lab.data.meaning_forms import FORMS

run = sys.argv[1] if len(sys.argv) > 1 else "runs/m1b-stored"
FR, AL = ["0.25", "0.5", "0.75"], ["1", "2", "4"]
out = {}
for p in sorted(glob.glob(run + "/*.json")):
    d = json.load(open(p))
    if "rows" not in d:
        continue
    R = [r for r in d["rows"] if r["used"]]
    med = lambda xs: float(np.median(xs)) if xs else None
    grid = {}
    for f in FR:
        for a in AL:
            k = f"{f}|{a}"
            same = med([r[f"E|{k}|{r['X']}"] for r in R])
            cross = med([r[f"E|{k}|{Y}"] for r in R for Y in FORMS if Y != r["X"]])
            grid[k] = dict(same=same, cross=cross, ratio=cross / same if same and same > 0 else None,
                           rand=med([r[f"rand|{k}"] for r in R]), wrong=med([r[f"wrong|{k}"] for r in R if f"wrong|{k}" in r]),
                           donor={Y: med([r[f"E|{k}|{Y}"] for r in R if r["X"] != Y]) for Y in FORMS})
    best = max(grid, key=lambda k: grid[k]["same"])
    g = grid[best]
    out[d["model"]] = dict(n=len(R), best=best, B0=g["same"] >= 0.3, ratio=g["ratio"],
                           B1=(g["ratio"] is not None and g["ratio"] >= 0.8), B1_specific=(g["ratio"] is not None and g["ratio"] <= 0.5),
                           B2=g["rand"] <= 0.15 and (g["wrong"] is None or g["wrong"] <= 0.15), grid=grid)
for m, v in out.items():
    g = v["grid"][v["best"]]
    print(m, "n", v["n"], "best", v["best"], "same", round(g["same"], 3), "cross", round(g["cross"], 3), "ratio",
          None if g["ratio"] is None else round(g["ratio"], 2), "rand", round(g["rand"], 3), "wrong", g["wrong"] and round(g["wrong"], 3),
          "B0", v["B0"], "B1", v["B1"], "B2", v["B2"])
    for k, x in v["grid"].items():
        print("   ", k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in x.items() if a != "donor"})
    print("    donors@best", {a: round(b, 2) for a, b in v["grid"][v["best"]]["donor"].items()})
json.dump(out, open(os.path.join(run, "score.json"), "w"), indent=1)
