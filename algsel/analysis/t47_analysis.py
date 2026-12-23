"""T47: four bits, SGD, batch 32, each arm at its better rate on the same 10 networks."""
import json, glob, numpy as np
D = {}
for f in glob.glob("runs/T47_four_bits_sgd/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; t = next((max(l["step"], 25) for l in r["log"] if l["accA0"] >= .9), None); D[c["arm"], c["lr"], c["init_seed"]] = (t or c["steps"], t is None)
assert len(D) == 60; S = range(19700, 19710); R = (.003, .01); B = np.random.default_rng(0).integers(0, 10, (10000, 10)); V = {}
for a in ("alone", "zero-out", "both"):
    M = {lr: np.median([D[a, lr, s][0] for s in S]) for lr in R}; b = min(M, key=M.get); V[a] = np.log([D[a, b, s][0] for s in S])
    print(f"{a:9s} median T by rate {[int(v) for v in M.values()]}, never {[sum(D[a, lr, s][1] for s in S) for lr in R]}, best rate {b}")
for a in ("alone", "zero-out"):
    v = V[a] - V["both"]; q = np.percentile(np.median(v[B], 1), [2.5, 97.5]); print(f"best against best, both vs {a}: {np.median(v):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}] x{np.exp(np.median(v)):.2f}, faster {(v > 0).sum()}/10")
