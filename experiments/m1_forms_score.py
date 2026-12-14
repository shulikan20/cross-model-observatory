"""Score M1 / H-041 (FINDINGS 2026-12-14 M1 expectations K0-K4; written before results)."""
import glob, json, os, sys
import numpy as np
from scipy.stats import spearmanr

from lab.data.meaning_forms import FORMS

run = sys.argv[1] if len(sys.argv) > 1 else "runs/m1-forms"
FR = ["0.25", "0.5", "0.75", "0.9"]
out = {}
for p in sorted(glob.glob(run + "/*.json")):
    d = json.load(open(p))
    if "rows" not in d:
        continue
    m, rows = d["model"], d["rows"]
    used_share = {X: float(np.mean([r["used"] for r in rows if r["X"] == X])) for X in FORMS}
    keep = [X for X in FORMS if used_share[X] >= 0.5]
    R = [r for r in rows if r["used"] and r["X"] in keep]
    res = dict(used_share=used_share, forms_kept=keep, n=len(R), by_f={})
    for f in FR:
        same = float(np.median([r[f"E|{f}|{r['X']}"] for r in R]))
        cross = float(np.median([r[f"E|{f}|{Y}"] for r in R for Y in keep if Y != r["X"]]))
        pair = {}
        for X in keep:
            for Y in keep:
                if X != Y:
                    rx = [r for r in R if r["X"] == X]
                    sx = np.median([r[f"E|{f}|{X}"] for r in rx])
                    pair[f"{X}|{Y}"] = dict(ratio=float(np.median([r[f"E|{f}|{Y}"] for r in rx]) / sx) if sx > 0 else None,
                                         geo=d["geo"][f"{f}|{X}|{Y}"]["same"] - d["geo"][f"{f}|{X}|{Y}"]["base"])
        ok = [v for v in pair.values() if v["ratio"] is not None]
        rho = float(spearmanr([v["geo"] for v in ok], [v["ratio"] for v in ok])[0]) if len(ok) > 3 else None
        donor = {Y: float(np.median([r[f"E|{f}|{Y}"] for r in R if r["X"] != Y])) for Y in keep}
        res["by_f"][f] = dict(same=same, cross=cross, ratio=cross / same if same > 0 else None,
                              sameval=float(np.median([r[f"sameval|{f}"] for r in R])),
                              noise=float(np.median([r[f"noise|{f}"] for r in R])),
                              geo_mean=float(np.mean([v["geo"] for v in pair.values()])), rho_geo_fn=rho, donor=donor)
    res["K1_layers"] = [f for f in ("0.5", "0.75", "0.9") if res["by_f"][f]["same"] >= 0.5
                        and res["by_f"][f]["cross"] >= 0.8 * res["by_f"][f]["same"]]
    res["K2"] = {f: res["by_f"][f]["sameval"] <= 0.15 and res["by_f"][f]["noise"] <= 0.15 for f in res["K1_layers"]}
    out[m] = res
out["K1"] = sum(bool(v["K1_layers"]) for k, v in out.items() if isinstance(v, dict) and "K1_layers" in v) >= 2
print(json.dumps({m: ({"by_f": {f: {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items() if k != "donor"}
                               for f, v in r["by_f"].items()}, "used": r["used_share"], "K1_layers": r["K1_layers"], "K2": r["K2"]}
                      if isinstance(r, dict) else r) for m, r in out.items()}, indent=1))
json.dump(out, open(os.path.join(run, "score.json"), "w"), indent=1)
