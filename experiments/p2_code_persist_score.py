"""Score A-persist (FINDINGS 2026-12-14 expectations): medians per model x rule over followed items."""
import glob, json, sys
import numpy as np
run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-code-persist"
P0 = P1 = 0
for p in sorted(glob.glob(f"{run}/*.json")):
    if p.endswith("score.json"):
        continue
    d = json.load(open(p)); m = d["model"]; n0 = n1 = 0
    for r in sorted({x["rule"] for x in d["rows"]}):
        U = [x for x in d["rows"] if x["rule"] == r and x["used"]]
        if len(U) < 5:
            print(m, r, "n", len(U), "(too few)"); continue
        md = lambda k: float(np.median([x[k] for x in U]))
        al = sys.argv[2] if len(sys.argv) > 2 else "2"
        t = dict(none=md("text|none"), q1=md(f"text|patch_q1|{al}"), q2=md(f"text|patch_q2|{al}"), rq1=md(f"text|rand_q1|{al}"))
        c = dict(none=md("code|none"), q1=md(f"code|patch_q1|{al}"), q2=md(f"code|patch_q2|{al}"), rq1=md(f"code|rand_q1|{al}"))
        n0 += t["q2"] >= 0.5; n1 += t["q1"] >= 0.2 and t["q1"] >= t["rq1"] + 0.2
        print(f"{m:11s} {r:7s} n {len(U):2d} | text ctx: none {t['none']:.2f} q1 {t['q1']:.2f} rand_q1 {t['rq1']:.2f} q2 {t['q2']:.2f}"
              f" | code ctx: none {c['none']:.2f} q1 {c['q1']:.2f} rand_q1 {c['rq1']:.2f} q2 {c['q2']:.2f}")
    P0 += n0 >= 2; P1 += n1 >= 2
print("P0 (local control, >= 2 rules in >= 2 models):", P0 >= 2, " P1 (persistence via states):", P1 >= 2)
