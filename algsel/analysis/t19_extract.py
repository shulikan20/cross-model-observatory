"""Compact per-run extract of a rule grid (T19/E12) so candidates can be compared off the Mac."""
import json, glob, sys, numpy as np
R = sys.argv[1]; out = []
for f in sorted(glob.glob(f"runs/{R}/raw/*.json")):
    r = json.load(open(f)); c = r["cfg"]; L = r["log"]
    o = dict(cap=c["steps"], grp=c.get("grp", R), cue=c["cue"], arm=c["arm"], seed=c["init_seed"], T=next((l["step"] for l in L if l["accA0"] >= c.get("thr", 0.9)), None), TB=next((l["step"] for l in L if l["accB"] >= 0.9), None))
    if c.get("thr2"): o["T2"] = next((l["step"] for l in L if l["accA0"] >= c["thr2"]), None)
    if r.get("pdiag"):
        S = [d["step"] for d in r["pdiag"]]; an = {l["step"]: l["a_norm"] for l in L}
        o.update(step=S, a=[round(an[s] / L[0]["a_norm"], 4) for s in S], **{k: [float(f"{d[k]:.4g}") for d in r["pdiag"]] for k in ("r", "K_out", "K_hid", "D_out", "D_hid")})
    out.append(o)
json.dump(out, open(f"runs/{R}_extract.json", "w"), separators=(",", ":")); print(len(out), "runs")
