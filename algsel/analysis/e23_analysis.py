"""E23 (docs/04v_protocol_E23.md): growth of the input-independent part of the final state, with and without helpers."""
import json, glob, numpy as np
S = range(20600, 20640); A = ("alone", "helper", "half-bit", "half-random")
def growth(r, k="g_common", step=400):   # log growth since step 0, last check at or before `step`
    return float(np.log([l for l in r["log"] if l["step"] <= step][-1][k] / r["log"][0][k]))
def t(r): return next((max(l["step"], 50) for l in r["log"] if l["accA0"] >= .9), r["cfg"]["steps"])
if __name__ == "__main__":
    D = {}
    for f in glob.glob("runs/E23_helper_growth/raw/*.json"):
        r = json.load(open(f)); D[r["cfg"]["arm"], r["cfg"]["init_seed"]] = r
    assert len(D) == 160, len(D); n = len(S); B = np.random.default_rng(0).integers(0, n, (10000, n))
    def ci(v): q = np.percentile(np.median(v[B], 1), [2.5, 97.5]); return f"{np.median(v):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}], above 0 in {(v > 0).sum()}/{n}"
    G = {a: np.array([growth(D[a, s]) for s in S]) for a in A}; T = {a: np.log([t(D[a, s]) for s in S]) for a in A}
    for a in A:
        m = lambda k, st: np.exp(np.median([growth(D[a, s], k, st) for s in S]))
        print(f"{a:12s} median T {np.exp(np.median(T[a])):.0f}, learned by 400: {(T[a] <= np.log(400)).sum()}, never {(T[a] == np.log(10000)).sum()}; common part x" + ", x".join(f"{m('g_common', st):.2f} at {st}" for st in (100, 200, 400)) + f"; length x{m('g_len', 400):.2f}, specific x{m('g_spec', 400):.2f} at 400")
    print("P1 growth(alone) - growth(helper):      ", ci(G["alone"] - G["helper"]))
    q = np.median(G["helper"][B], 1) / np.median(G["alone"][B], 1); print(f"P2 growth(helper) / growth(alone):        {np.median(G['helper']) / np.median(G['alone']):.2f} [{np.percentile(q, 2.5):.2f}, {np.percentile(q, 97.5):.2f}]")
    print("P3 growth(half-random) - growth(helper):", ci(G["half-random"] - G["helper"]))
    rk = lambda v: np.argsort(np.argsort(v))
    for a in A[1:]:
        print(f"{a}: growth prevented", ci(G["alone"] - G[a]), "; speed-up", ci(T["alone"] - T[a]), f"; rank correlation {np.corrcoef(rk(G['alone'] - G[a]), rk(T['alone'] - T[a]))[0, 1]:+.2f}")
