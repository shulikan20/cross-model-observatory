"""Score the M1b norm-matched follow-up (FINDINGS 2026-12-14 expectations N-a / N-b; written before results)."""
import glob, json, os, sys
import numpy as np
from lab.data.meaning_forms import FORMS

run = sys.argv[1] if len(sys.argv) > 1 else "runs/m1b-stored-nm"
base = sys.argv[2] if len(sys.argv) > 2 else "runs/m1b-stored"  # "none" for runs without an unmatched twin run
PROSE, OTHER = ("sentence", "paraphrase", "list"), ("german", "json", "story")
out = {}
for p in sorted(x for x in glob.glob(run + "/*.json") if not x.endswith("score.json")):
    d = json.load(open(p)); m = d["model"]
    R = [r for r in d["rows"] if r["used"]]
    B = [r for r in json.load(open(os.path.join(base, f"{m}.json")))["rows"] if r["used"]] if base != "none" else R
    k = "0.5|4"
    don = lambda RR, Y: float(np.median([r[f"E|{k}|{Y}"] for r in RR if r["X"] != Y]))
    nm = {Y: don(R, Y) for Y in FORMS}; un = {Y: don(B, Y) for Y in FORMS}
    nr = {Y: float(np.median([r[f"dnorm|0.5|{Y}"] for r in R if r["X"] != Y])) for Y in FORMS}
    cs = {Y: float(np.median([r[f"dcos|0.5|{Y}"] for r in R if r["X"] != Y])) for Y in FORMS}
    prose = float(np.mean([nm[Y] for Y in PROSE]))
    rel = {Y: nm[Y] / prose for Y in OTHER}
    out[m] = dict(norm_matched=nm, unmatched=un, norm_ratio=nr, cos=cs, prose_level=prose, rel_to_prose=rel,
                  verdict={Y: ("N-a smaller, same direction" if rel[Y] >= 0.8 and nr[Y] < 0.7 else
                               "N-b different direction" if rel[Y] < 0.6 else "intermediate") for Y in OTHER})
    print(m, "prose", round(prose, 2))
    for Y in FORMS:
        print("  ", Y, "nm", round(nm[Y], 2), "un", round(un[Y], 2), "norm", round(nr[Y], 2), "cos", round(cs[Y], 2),
              out[m]["verdict"].get(Y, ""))
# 2026-12-14: H-045 held-out reading (FINDINGS 2026-12-14 H-045 expectations, written before the confirm run)
ok = 0
for m, o in out.items():
    pl, nm, cs = o["prose_level"], o["norm_matched"], o["cos"]
    k1 = nm["json"] >= 0.8 * pl and nm["story"] >= 0.8 * pl
    k2 = nm["german"] < 0.6 * pl and cs["german"] <= min(cs["json"], cs["story"], cs["list"]) - 0.15
    o["K1"], o["K2"] = bool(k1), bool(k2); ok += k1 and k2
    print(m, "K1", k1, "K2", k2)
print("H-045 (K1 and K2 in >= 2 of 3 models):", ok >= 2)
json.dump(out, open(os.path.join(run, "score.json"), "w"), indent=1)
