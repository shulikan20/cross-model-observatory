"""Pre-registered E5 analysis (docs/04f_protocol_E5.md)."""
import json, glob, collections, numpy as np
INF = float("inf")
def first(L, k, t=0.9): return next((l["step"] for l in L if l.get(k, 0) >= t), INF)
D = collections.defaultdict(dict)
for f in glob.glob("runs/E5_tf_race/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; D[(c["layers"], c["K"], c["init_seed"])][c["cond"]] = r["log"]
def adopt(p): return "I" if p > 0.75 else "P" if p < 0.25 else "C"
rng = np.random.default_rng(0); errors = 0; nontie = 0; close = []; paired = []; coex = []; res = {}
for arch in (2, 3):
    for K in (12, 16, 20, 24, 28, 32):
        R = [D[k] for k in sorted(D) if k[:2] == (arch, K) and len(D[k]) == 3]
        TI = np.array([first(d["I"], "accI") for d in R]); TP = np.array([first(d["P"], "accP") for d in R])
        A = [adopt(d["mixed"][-1]["prefI"]) for d in R]; TM = np.array([first(d["mixed"], "accmixed") for d in R])
        cens = np.mean(~np.isfinite(TI)) + np.mean(~np.isfinite(TP))
        mI, mP = np.median(TI), np.median(TP); lr = np.log(mI / mP) if np.isfinite(mI) and np.isfinite(mP) else np.nan
        pred = "tie" if abs(lr) < 0.05 else ("I" if mI < mP else "P")
        dec = [a for a in A if a != "C"]; maj = max(set(dec), key=dec.count) if dec else "C"
        ok = None if pred == "tie" else (maj == pred)
        if ok is not None: nontie += 1; errors += (not ok)
        coex += [a == "C" for a in A]
        for i, d in enumerate(R):
            if A[i] != "C" and TI[i] != TP[i]: paired.append((arch * 100 + i, float((A[i] == "I") == (TI[i] < TP[i]))))
            if np.isfinite(TI[i]) and np.isfinite(TP[i]) and abs(np.log(TI[i] / TP[i])) < 0.3 and np.isfinite(TM[i]):
                close.append((arch * 100 + i, np.log(TM[i] / min(TI[i], TP[i]))))
        res[f"L{arch}_K{K}"] = dict(T_I=mI, T_P=mP, pred=pred, majority=maj, counts={x: A.count(x) for x in "IPC"}, correct=ok, censored=cens)
        print(f"L{arch} K={K:2d}: T_I {mI:6.0f} T_P {mP:6.0f} log-ratio {lr:+.2f} -> pred {pred:3s} | adopted I/P/C {A.count('I')}/{A.count('P')}/{A.count('C')} "
              f"majority {maj} correct={ok} | censored {cens:.2f} | median T_mix {np.median(TM):.0f}")
def cboot(pairs, fn):
    by = collections.defaultdict(list)
    for c, v in pairs: by[c].append(v)
    keys = list(by); est = fn([v for c, v in pairs]); bs = []
    for _ in range(10000):
        s = rng.choice(len(keys), len(keys)); bs.append(fn([v for j in s for v in by[keys[j]]]))
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
pa = cboot(paired, np.mean); cl = cboot(close, np.median) if close else (np.nan,) * 3
h1pop = "supported" if errors <= 1 else "falsified" if errors >= 3 else "inconclusive"
h2 = "H2-comp" if cl[1] > 0.15 else "H1-b" if (cl[1] >= -0.15 and cl[2] <= 0.15) else "facilitation" if cl[2] < -0.15 else "inconclusive"
print(f"\nH1-pop: {nontie - errors}/{nontie} non-tie cells correct -> {h1pop}")
print(f"H1-a per-seed paired accuracy {pa[0]:.3f} [{pa[1]:.3f},{pa[2]:.3f}] (n={len(paired)})")
print(f"Close races (n={len(close)}): median log(T_mix/min T_iso) {cl[0]:+.3f} [{cl[1]:+.3f},{cl[2]:+.3f}] -> {h2}")
print(f"Coexistence rate {np.mean(coex):.3f} -> winner-take-all {'yes' if np.mean(coex) < 0.10 else 'no'}")
json.dump(dict(cells=res, H1pop=h1pop, errors=errors, nontie=nontie, paired=pa, close=cl, H2=h2, coexist=float(np.mean(coex))),
          open("runs/E5_results.json", "w"), indent=1, default=float)
