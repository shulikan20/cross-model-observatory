"""T19 (exploratory): compare candidate rules for help vs harm. Clock: T_hat = first t with int q >= T_alone."""
import json, sys, collections, numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else "T19_rule"; CAP = 20000
X = json.load(open(f"runs/{R}_extract.json")); D = {(o["cue"], o["arm"], o["seed"]): o for o in X}
cues = list(dict.fromkeys(o["cue"] for o in X)); seeds = sorted({o["seed"] for o in X}); lams = sorted({o["arm"][5:] for o in X if o["arm"].startswith("mixed")})
gs, gv = np.log([1, 2, 4, 8, 16]), np.log([1, 1.31, 2.09, 4.0, 7.08])     # E3 calibration, width 128
g = lambda rho: np.exp(np.interp(np.log(rho), gs, gv))
med = lambda c, a, k: np.median([D[c, a, s][k] for s in seeds], 0)          # median over seeds, per step
def clock(q, step, T):                                                      # q held at its last value beyond the diagnostic window
    dt = np.diff(step); I = np.concatenate([[0], np.cumsum(np.maximum(q[:-1], 0) * dt)])
    if I[-1] >= T: return np.interp(T, I, step)
    ql = np.mean(np.maximum(q[-10:], 0)); return min(CAP, step[-1] + (T - I[-1]) / ql) if ql > 0 else CAP
rows = []
for c in cues:
    TA = np.median([D[c, "A", s]["T"] or CAP for s in seeds]); st = np.array(D[c, "R", seeds[0]]["step"])
    Kr = med(c, "R", "K_hid"); Ko = med(c, "R", "K_out"); pre = (st <= 1500); K0, Ko0 = np.mean(Kr[pre]), np.mean(Ko[pre]); aR = med(c, "R", "a")
    for l in lams:
        TM = np.median([D[c, "mixed" + l, s]["T"] or CAP for s in seeds]); a = "cue" + l
        r, rho, K, KO = (med(c, a, k) for k in ("r", "a", "K_hid", "K_out")); K = np.maximum(K, 0); KO = np.maximum(KO, 0)
        q = {"r": r, "r*g(rho)": r * g(np.maximum(rho, 1)), "r*sqrtK": r * np.sqrt(K / K0), "r*K^.25": r * (K / K0) ** .25, "r*sqrt(K+Ko)": r * np.sqrt((K + KO) / (K0 + Ko0)), "r*(KKo)^.25": r * (K / K0 * KO / Ko0) ** .25}
        rows.append(dict(cue=c, lam=l, F=np.log(TA / TM), TA=TA, TM=TM, ratio=np.median([D[c, a, s]["TB"] or CAP for s in seeds]) / TA,
                         P={k: np.log(TA / clock(v, st, TA)) for k, v in q.items()}, late=(r[15], rho[15], K[15] / K0, KO[15] / Ko0)))
print("cue lam |  F obs | " + " ".join(f"{k:>12s}" for k in rows[0]["P"]) + " | Tcue/Talone | at step 1500: r rho K/K0 Ko/Ko0")
for w in rows: print(f"{w['cue']:7s} {w['lam']} | {w['F']:+.2f} | " + " ".join(f"{v:+12.2f}" for v in w["P"].values()) + f" | {w['ratio']:.3f} | " + " ".join(f"{v:.2f}" for v in w["late"]))
F = np.array([w["F"] for w in rows]); big = np.abs(F) > 0.1
from numpy import corrcoef
rk = lambda v: np.argsort(np.argsort(v))
for k in rows[0]["P"]:
    p = np.array([w["P"][k] for w in rows]); print(f"{k:13s} sign {np.mean((np.sign(p) == np.sign(F))[big]):.2f} of {big.sum()}  spearman {corrcoef(rk(p), rk(F))[0,1]:+.2f}  median |err| {np.median(np.abs(p - F)):.2f}")
