"""T45: meanfix against known-trick rivals under SGD, by batch size."""
import json, glob, numpy as np
D = {}
for f in glob.glob("runs/T45_zero_out_sgd/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; t = next((max(l["step"], 50) for l in r["log"] if l["accA0"] >= .9), None); D[c["arm"], c["bs"], c["init_seed"]] = (t or c["steps"], t is None)
S = range(19400, 19420); B = np.random.default_rng(0).integers(0, 20, (10000, 20)); T = lambda a, b: np.array([D[a, b, s][0] for s in S], float)
def show(x, y): v = np.log(x / y); q = np.percentile(np.median(v[B], 1), [2.5, 97.5]); return f"F {np.median(v):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}] x{np.exp(np.median(v)):.2f}, faster {np.mean(v > 0):.2f}"
for b in (32, 64):
    for a in ("alone", "zero-out", "center", "meanfix", "zero-out+meanfix"):
        print(f"batch {b} {a:17s} median T {np.median(T(a, b)):.0f}, never {sum(D[a, b, s][1] for s in S)}", "" if a == "alone" else "against alone " + show(T("alone", b), T(a, b)))
    print(f"  meanfix against zero-out: {show(T('zero-out', b), T('meanfix', b))}\n  zero-out+meanfix against zero-out: {show(T('zero-out', b), T('zero-out+meanfix', b))}")
