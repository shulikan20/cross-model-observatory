"""T15c: E4 statistics for the MLP under T15's settings, per optimiser setting and width."""
import json, glob, collections, sys, numpy as np
rng = np.random.default_rng(0); RUN = sys.argv[1] if len(sys.argv) > 1 else "T15c_mlp_same_settings"
D = collections.defaultdict(dict); cap = {}
for f in glob.glob(f"runs/{RUN}/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; k = (c["opt"], c["lr"], c.get("width")); cap[k] = c["steps"]; key = "accB" if c["arm"] == "B" else "accA0"
    D[k + (c["arm"],)][c["init_seed"]] = next((l["step"] for l in r["log"] if l[key] >= 0.9), c["steps"])
def boot(v):
    v = np.asarray(v); b = np.median(rng.choice(v, (10000, len(v))), 1); return f"{np.median(v):+.3f} [{np.percentile(b,2.5):+.3f},{np.percentile(b,97.5):+.3f}] = x{np.exp(np.median(v)):.2f}"
for k in sorted(cap):
    A = D[k + ("A",)]; M = D[k + ("mixed",)]; S = D[k + ("A_s8",)]
    print(f"{k[0]} lr {k[1]} w{k[2]}: T alone {np.median(list(A.values())):.0f} mixed {np.median(list(M.values())):.0f} out x8 {np.median(list(S.values())):.0f} cue {np.median(list(D[k+('B',)].values())):.0f} | capped {[sum(v==cap[k] for v in d.values()) for d in (A,M,S)]} | "
          f"F {boot([np.log(A[s]/M[s]) for s in A])} | S {boot([np.log(A[s]/S[s]) for s in A])} n={len(A)}")
