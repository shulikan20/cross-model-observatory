"""T15: E4's statistics (parity learning time with the cue zeroed) for the transformer on the parity + cue task."""
import json, glob, collections, sys, numpy as np
rng = np.random.default_rng(0); RUN = sys.argv[1] if len(sys.argv) > 1 else "T15_bittf_e4"
def first(L, k, cap, t=0.9): return next((l["step"] for l in L if l[k] >= t), cap)   # not reached -> cap (as in E4)
D = collections.defaultdict(dict); cap = {}; G = collections.defaultdict(list); E = collections.defaultdict(list)
for f in glob.glob(f"runs/{RUN}/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; D[(c["opt"], c["arm"])][c["init_seed"]] = r["log"]; cap[c["opt"]] = c["steps"]
    G[(c["opt"], c["arm"])].append(r["log"][-1]["a_norm"] / r["log"][0]["a_norm"]); E[(c["opt"], c["arm"])].append(r["log"][-1]["prefA"])
def boot(v):
    v = np.asarray(v); b = np.median(rng.choice(v, (10000, len(v))), 1); return np.median(v), *np.percentile(b, [2.5, 97.5])
for o in sorted(cap):
    T = {a: {s: first(L, "accA0", cap[o]) for s, L in D[(o, a)].items()} for a in ("A", "mixed", "A_s8")}
    TB = [first(L, "accB", cap[o]) for L in D[(o, "B")].values()]
    cen = {a: sum(v == cap[o] for v in T[a].values()) for a in T}
    print(f"{o}: median parity T  alone {np.median(list(T['A'].values())):.0f}  mixed {np.median(list(T['mixed'].values())):.0f}  alone,out x8 {np.median(list(T['A_s8'].values())):.0f} | cue alone {np.median(TB):.0f} | not reached {cen}")
    for name, a in (("F  mixed", "mixed"), ("S  out x8", "A_s8")):
        m, lo, hi = boot([np.log(T["A"][s] / T[a][s]) for s in T["A"] if s in T[a]])
        print(f"   {name:9s} log(T_alone/T) {m:+.3f} [{lo:+.3f},{hi:+.3f}] = x{np.exp(m):.2f} speed-up")
    print(f"   final prefA (mixed) median {np.median(E[(o,'mixed')]):.2f} | readout growth  alone x{np.median(G[(o,'A')]):.1f}  cue x{np.median(G[(o,'B')]):.1f}  mixed x{np.median(G[(o,'mixed')]):.1f}")
