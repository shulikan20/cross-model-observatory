"""E20 (docs/04s_protocol_E20.md)."""
import json, glob, numpy as np
D = {}
for f in glob.glob("runs/E20_divisor/raw/*.json"):
    r = json.load(open(f)); D[r["cfg"]["arm"], r["cfg"]["init_seed"]] = r
A = ("alone", "meanfix", "meangrad", "bothfix", "scalefix"); S = range(20200, 20240); assert len(D) == 200
B = np.random.default_rng(0).integers(0, 40, (10000, 40)); bm = lambda v: np.median(np.asarray(v)[B], 1); pc = lambda b: np.percentile(b, [2.5, 97.5])
def t(r): return next((max(l["step"], 25) for l in r["log"] if l["accA0"] >= .9), r["cfg"]["steps"])
T = {a: np.array([t(D[a, s]) for s in S]) for a in A}; G = {a: np.log(T["alone"] / T[a]) for a in A}
gr = {a: np.array([np.log([l for l in D[a, s]["log"] if l["step"] <= 400][-1]["g_len"] / D[a, s]["log"][0]["g_len"]) for s in S]) for a in A}
for a in A: q = pc(bm(G[a])); print(f"{a:8s} median T {np.median(T[a]):.0f}, never {(T[a] == 10000).sum()}, gain {np.median(G[a]):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}] x{np.exp(np.median(G[a])):.2f}, faster {(G[a] > 0).sum()}/40, length by step 400 x{np.exp(np.median(gr[a])):.2f}")
share = lambda a: (np.median(G[a]) / np.median(G["meanfix"]), *pc(bm(G[a]) / bm(G["meanfix"])))
v = share("bothfix"); print(f"P1 bothfix share {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]: {'MET' if v[2] < .25 else 'NOT MET'}")
d = gr["alone"] - gr["scalefix"]; q = pc(bm(d)); print(f"P2 growth alone minus scalefix {np.median(d):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}], scalefix median length x{np.exp(np.median(gr['scalefix'])):.2f}: {'MET' if q[0] > 0 and np.median(gr['scalefix']) <= 0 else 'NOT MET'}")
v = share("meangrad"); print(f"P3 meangrad share {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]: {'MET' if v[1] > .75 else 'NOT MET'}")
