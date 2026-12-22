"""T15b: SGD, F = log(T_alone / T_mixed) for the parity (cue zeroed), fresh initialisations only."""
import json, glob, collections, numpy as np
rng = np.random.default_rng(0); D = collections.defaultdict(dict); CAP = 10000
for f in glob.glob("runs/T15b_bittf_sgd/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; assert c["probe_n"] == 1000 and c["opt"] == "sgd"
    D[c["arm"]][c["init_seed"]] = next((l["step"] for l in r["log"] if l["accA0"] >= 0.9), CAP)
S = sorted(set(D["A"]) & set(D["mixed"])); a = np.array([D["A"][s] for s in S]); m = np.array([D["mixed"][s] for s in S]); F = np.log(a / m)
b = np.median(rng.choice(F, (10000, len(F))), 1); lo, hi = np.percentile(b, [2.5, 97.5])
print(f"n={len(S)} pairs | median T alone {np.median(a):.0f} (IQR {np.percentile(a,25):.0f}-{np.percentile(a,75):.0f})  mixed {np.median(m):.0f} (IQR {np.percentile(m,25):.0f}-{np.percentile(m,75):.0f}) | capped alone {(a==CAP).sum()} mixed {(m==CAP).sum()}")
print(f"F median {np.median(F):+.3f} [{lo:+.3f},{hi:+.3f}] = x{np.exp(np.median(F)):.2f} | SD {F.std(ddof=1):.2f} | mixed faster in {(F>0).sum()}/{len(F)} | corr of log T alone vs mixed {np.corrcoef(np.log(a),np.log(m))[0,1]:+.2f}")
print("DECISION:", "facilitation" if lo > 0 else "competition" if hi < 0 else "no facilitation of MLP size (upper bound < x1.25)" if hi < np.log(1.25) else "INCONCLUSIVE")
