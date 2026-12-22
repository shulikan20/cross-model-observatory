"""T17: F = log(T_alone/T_mixed) for the parity (cue zeroed) vs how fast the cue is learned alone."""
import json, glob, collections, numpy as np
rng = np.random.default_rng(0); D = collections.defaultdict(dict); CAP = 20000
for f in glob.glob("runs/T17_cue_speed/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; k = "accB" if c["arm"] == "B" else "accA0"
    D[c["opt"], c["cue"], c["arm"]][c["init_seed"]] = next((l["step"] for l in r["log"] if l[k] >= 0.9), CAP)
for o in ("sgd", "adam"):
    for q in ("lin0.03", "lin0.1", "lin0.3", "lin1.0", "par2", "par1"):
        A, B = D[o, q, "A"], D[o, q, "B"]; line = f"{o:4s} {q:7s} parity alone {np.median(list(A.values())):6.0f} cue alone {np.median(list(B.values())):6.0f}"
        for l in ("lam0.9", "lam1.0"):
            M = D[o, q, l]; v = np.array([np.log(A[s] / M[s]) for s in sorted(A)]); b = np.percentile(np.median(rng.choice(v, (10000, len(v))), 1), [2.5, 97.5])
            line += f" | {l} F {np.median(v):+.2f} [{b[0]:+.2f},{b[1]:+.2f}] capped {sum(t==CAP for t in M.values())}/{len(M)}"
        print(line)
