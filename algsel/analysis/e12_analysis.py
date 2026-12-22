"""Pre-registered E12 analysis (docs/04l_protocol_E12.md): three rules for help vs harm, fixed on T19. Clock: T_hat = first t with int q >= T_alone."""
import json, sys, collections, numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else "E12_rule"; CAP = 20000
X = json.load(open(f"runs/{R}_extract.json")); D = {(o["cue"], o["arm"], o["seed"]): o for o in X}
cues = list(dict.fromkeys(o["cue"] for o in X)); seeds = sorted({o["seed"] for o in X}); lams = sorted({o["arm"][5:] for o in X if o["arm"].startswith("mixed")})
Cb = collections.defaultdict(list)
for o in json.load(open("runs/E12_calib_extract.json")): Cb[int(o["arm"][1:])].append(o["T"] or CAP)
gs = np.log(sorted(Cb)); gv = np.log([np.median(Cb[1]) / np.median(Cb[k]) for k in sorted(Cb)]); print("calibration g:", dict(zip(sorted(Cb), np.exp(gv).round(2))))
g = lambda rho: np.exp(np.interp(np.log(rho), gs, gv))
rng = np.random.default_rng(0)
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
        q = {"A": r * g(np.maximum(rho, 1)), "B": r * (K / K0 * KO / Ko0) ** .25, "r only": r}
        v = np.array([np.log((D[c, "A", s]["T"] or CAP) / (D[c, "mixed" + l, s]["T"] or CAP)) for s in seeds]); b = np.percentile(np.median(rng.choice(v, (10000, len(v))), 1), [2.5, 97.5])
        rows.append(dict(ci=b, dec=bool(b[0] > 0 or b[1] < 0), cap=TM >= CAP, cue=c, lam=l, F=np.log(TA / TM), TA=TA, TM=TM, ratio=np.median([D[c, a, s]["TB"] or CAP for s in seeds]) / TA,
                         P={k: np.log(TA / clock(v, st, TA)) for k, v in q.items()}, late=(r[15], rho[15], K[15] / K0, KO[15] / Ko0)))
for w in rows: w["P"]["C"] = np.log(w["ratio"] / 0.12)       # sign rule only: help iff T_cue / T_alone > 0.12
print("cue lam | F obs [CI] | predicted A, B, r only | Tcue/Talone (C: help if > 0.12)")
for w in rows: print(f"{w['cue']:8s} {w['lam']:4s} | {w['F']:+.2f} [{w['ci'][0]:+.2f},{w['ci'][1]:+.2f}]{'*' if w['dec'] else ' '}{' capped' if w['cap'] else ''} | {w['P']['A']:+.2f} {w['P']['B']:+.2f} {w['P']['r only']:+.2f} | {w['ratio']:.3f}")
d = [w for w in rows if w["dec"]]; u = [w for w in rows if not w["cap"]]; pos = sum(w["F"] > 0 for w in d)
print(f"decisive cells {len(d)}: {pos} help, {len(d)-pos} harm; always-guess-majority {max(pos, len(d)-pos)/len(d):.2f}"); info = min(pos, len(d) - pos) >= 4
rk = lambda v: np.argsort(np.argsort(v))
for k in ("A", "B", "C", "r only"):
    sg = np.mean([np.sign(w["P"][k]) == np.sign(w["F"]) for w in d]); sp = np.corrcoef(rk([w["P"][k] for w in u]), rk([w["F"] for w in u]))[0, 1]; e = np.median([abs(w["P"][k] - w["F"]) for w in u])
    ok = sg >= .85 and sp >= .8 and e <= .25
    print(f"rule {k:6s} sign {sg:.2f}  spearman {sp:+.2f}  " + (f"median |err| {e:.2f}  -> {'UNINFORMATIVE GRID' if not info else 'SUPPORTED' if ok else 'NOT SUPPORTED'}" if k != "C" else f"-> {'UNINFORMATIVE GRID' if not info else 'sign rule SUPPORTED' if sg >= .85 else 'sign rule NOT SUPPORTED'}"))
