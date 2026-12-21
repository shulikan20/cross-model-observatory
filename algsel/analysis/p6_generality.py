"""P6: per variant, plain-clock R for parity in mixed, and output-scale(x8) speed-up in isolation."""
import json, glob, sys, collections, numpy as np
INF = float("inf"); B = 20000
def first(log, key, thr=0.9):
    for l in log:
        if l[key] >= thr: return l["step"]
    return INF
def clock(log, T):
    I = 0.0
    for a, b in zip(log[:-1], log[1:]):
        I += 2 * a["cB"] * (b["step"] - a["step"])
        if I >= T: return b["step"]
    return INF
name = sys.argv[1] if len(sys.argv) > 1 else "P6_generality"
idx = collections.defaultdict(dict)
for f in glob.glob(f"runs/{name}/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]
    idx[(c["variant"], c["init_seed"])][c["cond"] + ("_s8" if c.get("out_scale") else "")] = r["log"]
for v in sorted({k[0] for k in idx}):
    TA, TM, TL, TS, R, pref = [], [], [], [], [], []
    for k in sorted(k for k in idx if k[0] == v):
        d = idx[k]
        if len(d) < 4: continue
        ta = first(d["A"], "accA0"); tm = first(d["mixed"], "accA0"); th = clock(d["B"], ta) if np.isfinite(ta) else INF
        TA.append(ta); TM.append(tm); TL.append(first(d["B"], "accB")); TS.append(first(d["A_s8"], "accA0")); pref.append(d["mixed"][-1]["prefA"])
        if np.isfinite(tm) or np.isfinite(th): R.append(np.log((tm if np.isfinite(tm) else B) / (th if np.isfinite(th) else B)))
    md = lambda x: np.median(x)
    print(f"{v:9s} n={len(TA)} T_P_iso {md(TA):6.0f} T_L_iso {md(TL):6.0f} T_P_mix {md(TM):6.0f} (x{md(TA)/md(TM):.2f})  plain-clock R {md(R):+.2f}  "
          f"| out_scale8 speed-up x{md(TA)/md(TS):.2f} | final prefA {np.mean(pref):.2f}")
