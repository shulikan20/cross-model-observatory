"""T42: known tricks and single repairs against both repairs, each at its best rate on the same 20 initialisations (this favours every arm equally)."""
import json, glob, collections, sys, numpy as np
D = collections.defaultdict(dict)
for a, lr, s, t, nv in json.load(open("runs/E18_mac_part_T.json")):
    if s >= 18920: D[a, lr][s] = (t, nv)
for f in glob.glob("runs/T42_known_tricks/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; t = next((max(l["step"], 25) for l in r["log"] if l["accA0"] >= .9), None); D[c["arm"], c["lr"]][c["init_seed"]] = (t or c["steps"], t is None)
S = range(18920, 18940); B = np.random.default_rng(0).integers(0, 20, (10000, 20)); V = {}
for a in ("alone", "warmup", "zero-out", "center", "meanfix", "both"):
    M = {lr: np.median([D[a, lr][s][0] for s in S]) for lr in (.0001, .0003, .001)}; b = min(M, key=M.get); V[a] = np.array([D[a, b][s][0] for s in S], float)
    print(f"{a:9s} median T by rate {[int(v) for v in M.values()]}, never {[sum(D[a, lr][s][1] for s in S) for lr in M]}, best rate {b}")
for a in V:
    if a == "both": continue
    v = np.log(V[a] / V["both"]); q = np.percentile(np.median(v[B], 1), [2.5, 97.5]); print(f"both against {a:9s} F {np.median(v):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}] x{np.exp(np.median(v)):.2f}, both faster in {np.mean(v > 0):.2f}")
