"""E19 (docs/04r): batch-size dependence of the repair's gain (P1) and repair against zero-out (P2)."""
import json, glob, numpy as np
D = {}
for f in glob.glob("runs/E19_batch_rival/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; t = next((max(l["step"], 25) for l in r["log"] if l["accA0"] >= .9), None); D[c["arm"], c["bs"], c["init_seed"]] = (t or c["steps"], t is None)
S = range(19500, 19540); assert len(D) == 240; B = np.random.default_rng(0).integers(0, 40, (10000, 40)); T = lambda a, b: np.log([D[a, b, s][0] for s in S])
def show(v): q = np.percentile(np.median(v[B], 1), [2.5, 97.5]); return f"{np.median(v):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}] x{np.exp(np.median(v)):.2f}, above 0 in {(v > 0).sum()}/40"
for b in (32, 256):
    for a in ("alone", "zero-out", "meanfix"): print(f"batch {b} {a:9s} median T {np.exp(np.median(T(a, b))):.0f}, never {sum(D[a, b, s][1] for s in S)}")
    print("   meanfix vs alone", show(T("alone", b) - T("meanfix", b)), "\n   zero-out vs alone", show(T("alone", b) - T("zero-out", b)))
print("P1 F(32) - F(256):", show(T("alone", 32) - T("meanfix", 32) - T("alone", 256) + T("meanfix", 256)))
print("P2 meanfix vs zero-out, batch 32:", show(T("zero-out", 32) - T("meanfix", 32)), "\n   (batch 256:", show(T("zero-out", 256) - T("meanfix", 256)) + ")")
