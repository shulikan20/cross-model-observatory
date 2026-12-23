"""E18 (docs/04q): best-against-best Adam, rate chosen on 18900-18919, tested on 18920-18939."""
# The runs were split over two machines by initialisation: "python e18_analysis.py extract RUN" writes a run's learning times to runs/RUN_T.json.
import json, glob, collections, sys, numpy as np
D = collections.defaultdict(dict)
if sys.argv[1:2] == ["extract"]:
    out = []
    for f in sorted(glob.glob(f"runs/{sys.argv[2]}/raw/*.json")):
        r = json.load(open(f)); c = r["cfg"]; t = next((max(l["step"], 25) for l in r["log"] if l["accA0"] >= .9), None); out.append([c["arm"], c["lr"], c["init_seed"], t or c["steps"], t is None])
    json.dump(out, open(f"runs/{sys.argv[2]}_T.json", "w")); sys.exit(f"wrote {len(out)} runs")
for name, seeds in (("E18_adam_best", range(18900, 18914)), ("E18_mac_part", range(18914, 18940))):
    for a, lr, s, t, never in json.load(open(f"runs/{name}_T.json")):
        if s in seeds: D[a, lr][s] = (t, never)
assert all(len(v) == 40 for v in D.values()) and len(D) == 8
A, B = range(18900, 18920), range(18920, 18940); best = {}
for a in ("alone", "both"):
    M = {lr: np.median([D[a, lr][s][0] for s in A]) for lr in (.0001, .0003, .001, .003)}; best[a] = min(M, key=M.get); print(a, "choice set medians", M, "-> chosen", best[a])
x, y = ([D[a, best[a]][s] for s in B] for a in ("alone", "both")); v = np.log([p[0] / q[0] for p, q in zip(x, y)])
X = np.random.default_rng(0).integers(0, 20, (10000, 20)); q = np.percentile(np.median(v[X], 1), [2.5, 97.5])
print(f"TEST median T {np.median([p[0] for p in x]):.0f} vs {np.median([p[0] for p in y]):.0f}; never {sum(p[1] for p in x)} vs {sum(p[1] for p in y)}")
print(f"PRIMARY F {np.median(v):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}] x{np.exp(np.median(v)):.2f}, helped {np.mean(v > 0):.2f}")
