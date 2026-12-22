"""E10 (pre-registered, docs/04k_protocol_E10.md): F = log(T_alone/T_mixed) for the parity (cue zeroed) vs how fast the cue is learned alone."""
import json, glob, collections, numpy as np
rng = np.random.default_rng(0); D = collections.defaultdict(dict); CAP = 20000; R = {}
for f in glob.glob("runs/E10_cue_speed/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; k = "accB" if c["arm"] == "B" else "accA0"
    D[c["opt"], c["cue"], c["arm"]][c["init_seed"]] = next((l["step"] for l in r["log"] if l[k] >= 0.9), CAP)
for o in ("sgd", "adam"):
    for q in ("lin0.1", "lin1.0", "par1"):
        A, B = D[o, q, "A"], D[o, q, "B"]; line = f"{o:4s} {q:7s} parity alone {np.median(list(A.values())):6.0f} cue alone {np.median(list(B.values())):6.0f}"
        for l in ("lam0.9", "lam1.0"):
            M = D[o, q, l]; v = np.array([np.log(A[s] / M[s]) for s in sorted(A)]); b = np.percentile(np.median(rng.choice(v, (10000, len(v))), 1), [2.5, 97.5])
            R[o, q, l] = b
            line += f" | {l} F {np.median(v):+.2f} [{b[0]:+.2f},{b[1]:+.2f}] capped {sum(t==CAP for t in M.values())}/{len(M)}"
        print(line)
ok = lambda c: print("  ", c[0], "PASS" if c[1] else "FAIL") or c[1]
L = ("lam0.9", "lam1.0")
h = [ok(("P1 SGD slow cue helps, " + l, R["sgd", "lin0.1", l][0] > 0)) for l in L]
f = [ok((f"P2 SGD fast cue {q} harms, " + l, R["sgd", q, l][1] < 0)) for q in ("lin1.0", "par1") for l in L]
n = [ok((f"P3 Adam {q} harms, " + l, R["adam", q, l][1] < 0)) for q in ("lin0.1", "lin1.0", "par1") for l in L]
print("PRIMARY (P1 and P2):", "CONFIRMED" if all(h + f) else "NOT CONFIRMED", "| SECONDARY (P3):", "CONFIRMED" if all(n) else "NOT CONFIRMED")
