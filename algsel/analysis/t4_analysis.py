"""T4 analysis: interaction sign in the transformer under Adam vs SGD (same statistic as E5)."""
import json, glob, collections, sys, numpy as np
RUN = sys.argv[1] if len(sys.argv) > 1 else "T4_tf_optimizer"
INF = float("inf"); rng = np.random.default_rng(0)
def first(L, k, t=0.9): return next((l["step"] for l in L if l.get(k, 0) >= t), INF)
D = collections.defaultdict(dict); CL = collections.defaultdict(list)
for f in glob.glob(f"runs/{RUN}/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; arm = f"{c['opt']}{c['lr']}{'+clip' if c.get('clip') else ''}"
    D[(arm, c["K"], c["init_seed"])][c["cond"]] = r["log"]; CL[arm].append(r.get("clip_frac", 0))
def boot(x, nb=10000):
    x = np.asarray(x); return float(np.median(x)), *np.percentile([np.median(rng.choice(x, len(x))) for _ in range(nb)], [2.5, 97.5]).tolist()
for arm in sorted({k[0] for k in D}):
    allr, close, adopt = [], [], collections.Counter()
    for K in sorted({k[1] for k in D if k[0] == arm}):
        TI, TP, TM = [], [], []
        for s in sorted({k[2] for k in D if k[0] == arm}):
            L = D.get((arm, K, s), {})
            if len(L) < 3: continue
            ti, tp, tm = first(L["I"], "accI"), first(L["P"], "accP"), first(L["mixed"], "accmixed")
            TI.append(ti); TP.append(tp); TM.append(tm)
            p = L["mixed"][-1]["prefI"]; adopt["I" if p > .75 else "P" if p < .25 else "C"] += 1
            if np.isfinite([ti, tp, tm]).all():
                v = np.log(tm / min(ti, tp)); allr.append(v)
                if abs(np.log(ti / tp)) < 0.3: close.append(v)
        print(f"{arm:14s} K={K}: median T_I {np.median(TI):6.0f}  T_P {np.median(TP):6.0f}  T_mix {np.median(TM):6.0f}")
    b = boot(allr) if allr else (np.nan,)*3; bc = boot(close) if close else (np.nan,)*3
    print(f"  {arm}: log(T_mix/min T_iso) all n={len(allr)} {b[0]:+.3f} [{b[1]:+.3f},{b[2]:+.3f}] | close races n={len(close)} {bc[0]:+.3f} [{bc[1]:+.3f},{bc[2]:+.3f}] | adoption I/P/C {adopt['I']}/{adopt['P']}/{adopt['C']} | clip active {np.mean(CL[arm]):.2f} of steps\n")
