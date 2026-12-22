"""Plain explained-away clock R = log(T_P^mix / clock) per group, for any parity+linear-cue run folder.
Usage: python analysis/clock_generic.py RUN key1 key2 ...   (keys from cfg used for grouping; 'alpha' = lin alpha)"""
import json, glob, sys, collections, numpy as np
B = 20000; INF = float("inf")
def first(L, k, t=0.9): return next((l["step"] for l in L if l.get(k, -1) >= t), INF)
def clock(L, T):
    I = 0.0
    for a, b in zip(L[:-1], L[1:]):
        I += 2 * a["cB"] * (b["step"] - a["step"])
        if I >= T: return b["step"]
    return INF
name, keys = sys.argv[1], sys.argv[2:]
get = lambda c, k: c["lin"]["alpha"] if k == "alpha" else c.get(k)
idx = collections.defaultdict(dict)
for f in glob.glob(f"runs/{name}/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; idx[tuple(get(c, k) for k in keys) + (c["init_seed"],)][c["cond"]] = r["log"]
rng = np.random.default_rng(0)
for g in sorted({k[:-1] for k in idx}, key=str):
    R, TA, TM, und = [], [], [], 0
    for k in [k for k in idx if k[:-1] == g]:
        d = idx[k]
        if len(d) < 3: continue
        ta = first(d["A"], "accA0"); tm = first(d["mixed"], "accA0"); th = clock(d["B"], ta) if np.isfinite(ta) else INF
        TA.append(ta); TM.append(tm)
        if not np.isfinite(tm) and not np.isfinite(th): und += 1; continue
        R.append(np.log((tm if np.isfinite(tm) else B) / (th if np.isfinite(th) else B)))
    bs = [np.median(rng.choice(R, len(R))) for _ in range(5000)] if R else [np.nan]
    print(f"{dict(zip(keys, g))}: n={len(TA)} undef={und} T_P_iso {np.median(TA):.0f} T_P_mix {np.median(TM):.0f} "
          f"| plain-clock R {np.median(R) if R else np.nan:+.2f} [{np.percentile(bs,2.5):+.2f},{np.percentile(bs,97.5):+.2f}]")
