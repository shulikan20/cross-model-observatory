"""Score H-085 (FINDINGS 2026-12-16 pre-registration, written before results).

Held-out operator rules, replacement contrast, cross-validated layer choice (val run -> test run), per token group:
  diffw (positions whose tokens differ between twins) and restw (token-identical positions after the first difference).
ratio_g = median random-init / median trained (test, val-chosen layer pair), statistic (rep_c-rep_f)-(repsh_c-repsh_f).
  P1 (key): ratio_restw <= ratio_diffw - 0.2.      P2 (strong form): ratio_diffw >= 0.5 and ratio_restw <= 0.2.
  Kill: ratio_restw >= ratio_diffw.                Precondition: trained median > 0.05 in both groups, else untestable.
    python3 experiments/p2_h085_score.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from experiments.p2_randdonor_xval_score import xval  # noqa: E402

val, test = "runs/p2-h085-val", "runs/p2-h085-test"
res = {g: xval("rep", val, test, g) for g in ("diffw", "restw", "both")}
r = {g: res[g]["ratio"] for g in res}
t = {g: res[g]["trained median test (val-chosen layer)"] for g in res}
pre = t["diffw"] > 0.05 and t["restw"] > 0.05
out = dict(groups=res, precondition=bool(pre))
if not pre:
    out["verdict"] = "untestable (trained effect <= 0.05 in a group)"
else:
    p1 = r["restw"] <= r["diffw"] - 0.2
    p2 = r["diffw"] >= 0.5 and r["restw"] <= 0.2
    kill = r["restw"] >= r["diffw"]
    out.update(P1=bool(p1), P2=bool(p2), kill=bool(kill),
               verdict="killed" if kill else ("supported (strong form)" if p2 else ("supported" if p1 else "not supported")))
lines = [f"{g:6s} trained {t[g]:.3f} random {res[g]['random median test (val-chosen layer)']:.3f} ratio {r[g]:.2f} "
         f"(n {res[g]['trained n']}/{res[g]['random n']}) per-random {json.dumps({k: round(v, 3) for k, v in res[g]['per random donor (median test)'].items()})}"
         for g in res]
lines.append(f"verdict: {out['verdict']}")
print("\n".join(lines))
open(os.path.join(test, "score.txt"), "w").write("\n".join(lines) + "\n")
json.dump(out, open(os.path.join(test, "score.json"), "w"), indent=1)
