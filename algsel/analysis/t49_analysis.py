"""T49: gain of each arm over alone, and how much the raw final state grew (length seen by the normalisation, input-independent part, input-specific part)."""
import json, glob, numpy as np
D = {}
for f in glob.glob("runs/T49_growth/raw/*.json"):
    r = json.load(open(f)); D[r["cfg"]["arm"], r["cfg"]["init_seed"]] = r
A = ("alone", "meanfix", "meangrad", "scalefix", "bothfix", "fwdfix", "bwdfix", "yoke"); S = range(19900, 19920); assert len(D) == 160
B = np.random.default_rng(0).integers(0, 20, (10000, 20))
def ci(v): v = np.asarray(v); q = np.percentile(np.median(v[B], 1), [2.5, 97.5]); return f"{np.median(v):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}]"
def t(r): return next((max(l["step"], 25) for l in r["log"] if l["accA0"] >= .9), r["cfg"]["steps"])
def at(r, step, k): return [l for l in r["log"] if l["step"] <= step][-1][k]
T = {a: np.log([t(D[a, s]) for s in S]) for a in A}; G = {a: T["alone"] - T[a] for a in A}
gr = lambda a, step, k: np.array([np.log(at(D[a, s], step, k) / D[a, s]["log"][0][k]) for s in S])
for a in A:
    print(f"{a:8s} median T {np.exp(np.median(T[a])):.0f}, never {sum(D[a, s]['log'][-1]['step'] >= 10000 and t(D[a, s]) == 10000 for s in S)}, gain {ci(G[a])}")
    for st in (200, 400): print(f"   growth to step {st} (x, median): length {np.exp(np.median(gr(a, st, 'g_len'))):.2f}, common part {np.exp(np.median(gr(a, st, 'g_common'))):.2f}, specific part {np.exp(np.median(gr(a, st, 'g_spec'))):.2f}")
sh = np.median(G["bothfix"][B], 1) / np.median(G["scalefix"][B], 1); print(f"P1 length growth to step 400, scalefix share of alone's log growth: {np.median(gr('scalefix', 400, 'g_len')) / np.median(gr('alone', 400, 'g_len')):.2f}; alone minus scalefix {ci(gr('alone', 400, 'g_len') - gr('scalefix', 400, 'g_len'))}")
print(f"P2 bothfix share of scalefix's gain: {np.median(G['bothfix']) / np.median(G['scalefix']):.2f} [{np.percentile(sh, 2.5):.2f}, {np.percentile(sh, 97.5):.2f}]")
y = [at(D["yoke", s], t(D["yoke", s]), "g_yoke") for s in S]; al = [at(D["alone", s], t(D["alone", s]), "g_len") / D["alone", s]["log"][0]["g_len"] for s in S]
print(f"P3 divisor imposed on yoke when it learns: median {np.median(y):.2f}, range {min(y):.2f} to {max(y):.2f}; plain network's own growth when it learns: median {np.median(al):.2f}")
