"""T48: log gain of each route variant over alone; share of meanfix's gain; fwdfix against bwdfix. Paired by initialisation."""
import json, glob, numpy as np
D = {}
for f in glob.glob("runs/T48_routes/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; t = next((max(l["step"], 25) for l in r["log"] if l["accA0"] >= .9), None); D[c["arm"], c["init_seed"]] = (t or c["steps"], t is None)
assert len(D) == 160; S = range(19800, 19820); B = np.random.default_rng(0).integers(0, 20, (10000, 20)); T = lambda a: np.log([D[a, s][0] for s in S])
def ci(v): q = np.percentile(np.median(v[B], 1), [2.5, 97.5]); return f"{np.median(v):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}]"
G = {a: T("alone") - T(a) for a in ("meanfix", "meanfwd", "meangrad", "scalefix", "fwdfix", "bwdfix", "yoke")}; ref = np.median(G["meanfix"])
print(f"alone    median T {np.exp(np.median(T('alone'))):.0f}, never {sum(D['alone', s][1] for s in S)}")
for a, v in G.items():
    sh = np.median(v[B], 1) / np.median(G["meanfix"][B], 1); q = np.percentile(sh, [2.5, 97.5])
    print(f"{a:8s} median T {np.exp(np.median(T(a))):.0f}, never {sum(D[a, s][1] for s in S)}, gain {ci(v)} x{np.exp(np.median(v)):.2f}, share of meanfix's gain {np.median(v) / ref:.2f} [{q[0]:.2f}, {q[1]:.2f}]")
print("fwdfix minus bwdfix:", ci(G["fwdfix"] - G["bwdfix"])); print("meanfwd minus meangrad:", ci(G["meanfwd"] - G["meangrad"]))
