"""Explained-away clock (H1-e), exploratory implementation.
For each (arch, alpha, init, data): T_P_iso from isolated-parity run (accA0>=0.9, falls back to accA),
c_L(t) from the isolated-linear run (cB on its own distribution), c_M(t) from the mixed run.
Prediction: T_P_mix_hat = first t with  sum_{s<t} 2 c(s) dt >= T_P_iso.  Observed: first t with accA0>=0.9 in mixed."""
import json, glob, sys, collections, numpy as np
INF = float("inf")
def first(log, key, thr=0.9):
    for l in log:
        if l.get(key, -1) >= thr: return l["step"]
    return INF
def clock(log, ckey, target):
    I = 0.0
    for a, b in zip(log[:-1], log[1:]):
        I += 2 * a[ckey] * (b["step"] - a["step"])
        if I >= target: return b["step"]
    return INF
name = sys.argv[1]
idx = collections.defaultdict(dict)
for f in glob.glob(f"runs/{name}/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]
    idx[(c["arch"], c["lin"]["alpha"], c["init_seed"], c["data_seed"])][c["cond"]] = r["log"]
for k in sorted(idx):
    d = idx[k]
    if len(d) < 3: continue
    TP = first(d["A"], "accA0"); TL = first(d["B"], "accB")
    obs = first(d["mixed"], "accA0")
    pL = clock(d["B"], "cB", TP) if np.isfinite(TP) else INF
    pM = clock(d["mixed"], "cM", TP) if np.isfinite(TP) else INF
    pref = d["mixed"][-1]["prefA"]
    print(f"{k[0]:9s} a={k[1]:<5} init {k[2]} | T_P_iso {TP:>6} T_L_iso {TL:>6} | mixed: P-transition obs {obs:>6}  clock(isoL) {pL:>6}  clock(mixed) {pM:>6} | final prefA {pref:.2f}")
