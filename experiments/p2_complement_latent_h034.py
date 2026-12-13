"""Score H-034 (FINDINGS 2026-12-13 C2 held-out expectations P1-P4; written before the test results).
Reads runs/p2-complement-latent-test/summary.json (from p2_complement_latent_score.py on that run)."""
import json, sys
import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-complement-latent-test"
o = json.load(open(run + "/summary.json"))
Bs = sorted({k.split("|")[0] for k in o})
def cross(B, f, k):
    d = o[f"{B}|{f}"]; return float(np.mean([d[f"{A}|{k}"][0] for A in Bs if A != B]))
P = {1: [], 2: [], 3: [], 4: []}
print("B           cross lat .08 | third .08 | self lat .08 | own_R .08 | cross lat .5")
for B in Bs:
    cl, th = cross(B, 0.08, "lat"), cross(B, 0.08, "third")
    sl, ow = o[f"{B}|0.08"][f"{B}|lat"][0], o[f"{B}|0.08"]["own_R"][0]
    c5 = cross(B, 0.5, "lat")
    print(f"{B:11s} {cl:+.2f}          {th:+.2f}       {sl:+.2f}          {ow:+.2f}       {c5:+.2f}")
    P[1].append(cl >= 0.25); P[2].append(cl - th >= 0.20)
    P[3].append(cl >= 0.85 * sl and cl >= 0.85 * ow); P[4].append(c5 <= 0.10)
res = {f"P{k}": dict(n=int(sum(v)), met=bool(sum(v) >= 3)) for k, v in P.items()}
for k, v in res.items():
    print(k, f"{v['n']}/{len(Bs)}", "MET" if v["met"] else "not met")
res["H-034"] = "refuted" if not (res["P1"]["met"] and res["P2"]["met"]) else ("confirmed" if all(v["met"] for v in res.values() if isinstance(v, dict)) else "partly")
print("H-034:", res["H-034"])
json.dump(res, open(run + "/h034.json", "w"), indent=1)
