"""T2: transformer race across in-weights difficulty K. Per K: isolated T_I, T_P (Adam), mixed final prefI and T_mix."""
import json, glob, sys, collections, numpy as np
name = sys.argv[1] if len(sys.argv) > 1 else "T2_tf_Ksweep"
def first(L, k, t=0.9): return next((l["step"] for l in L if l.get(k, 0) >= t), np.inf)
D = collections.defaultdict(dict)
for f in glob.glob(f"runs/{name}/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]
    D[(c["opt"], c["lr"], c["K"], c["init_seed"])][c["cond"]] = r["log"]
for grp in sorted({k[:3] for k in D}):
    rows = [D[k] for k in D if k[:3] == grp]
    TI = [first(d["I"], "accI") for d in rows if "I" in d]; TP = [first(d["P"], "accP") for d in rows if "P" in d]
    M = [d["mixed"] for d in rows if "mixed" in d]
    pref = [L[-1]["prefI"] for L in M]; TM = [first(L, "accmixed") for L in M]
    traj = np.median([[next(l["prefI"] for l in L if l["step"] >= s) for s in (500, 1000, 2000, 3000)] for L in M if L[-1]["step"] >= 3000], 0) if M else None
    print(f"{grp}: T_I {np.median(TI) if TI else '-'}  T_P {np.median(TP) if TP else '-'} | mixed n={len(M)} final prefI {np.round(pref,2).tolist()}  "
          f"T_mix {np.median(TM) if TM else '-'}  prefI@500/1000/2000/3000 {None if traj is None else np.round(traj,2).tolist()}")
