"""G1 (docs/09_protocol_G1.md)."""
import json, glob, sys, numpy as np
sys.path.insert(0, "src"); from compare import TB, label
M = ("cka", "rsa", "stitch_task", "stitch_match", "swap"); C = ("neutral_stitch", "neutral_behaviour"); OUT = "runs/G1"
def auc(p, n): p, n = np.asarray(p), np.asarray(n); return ((p[:, None] > n).mean() + .5 * (p[:, None] == n).mean()) if len(p) and len(n) else np.nan
def passes(v, null, own, m, chance):   # the usual standard
    return v > np.percentile(null, 95) and (m in ("cka", "rsa") or (v - chance) >= .5 * (own - chance))
if __name__ == "__main__":
    nets = {}; [nets.__setitem__((j["tb"], j["seed"]), j) for f in glob.glob(OUT + "/raw/[sp]*_*.json") if "pair_" not in f for j in [json.load(open(f))]]
    P = [json.load(open(f)) for f in glob.glob(OUT + "/raw/pair_*.json")]; rng = np.random.default_rng(0)
    for tb, T in TB.items():
        L = {s: label(j) for (t, s), j in nets.items() if t == tb}; print(f"\n{tb}: strategy 0: {sum(v == 0 for v in L.values())}, strategy 1: {sum(v == 1 for v in L.values())}, dropped {sum(v is None for v in L.values())}")
        Q = [p for p in P if p["tb"] == tb]; rec = sorted({p["rec"] for p in Q})
        for l in map(str, T.sites):
            print(f" layer {l}   {'method':18s} same  different  untrained | false alarms  hits | AUC")
            for m in M + C:
                S = {(p["donor"], p["rec"]): p["s"][l][m] for p in Q}; null = [v for (d, r), v in S.items() if d >= 90000]
                real = [(d, r) for d, r in S if d < 90000 and d != r]; same = {k: L[k[0]] == L[k[1]] for k in real}; ps = {k: passes(S[k], null, S[k[1], k[1]], m, T.chance) for k in real}
                a = auc([S[k] for k in real if same[k]], [S[k] for k in real if not same[k]]); bs = []
                for _ in range(2000):   # resample networks within each strategy
                    w = {r: 0 for r in rec}
                    for st in (0, 1):
                        g = [r for r in rec if L[r] == st]
                        for r in rng.choice(g, len(g)): w[r] += 1
                    W = np.array([w[d] * w[r] for d, r in real]); v = np.array([S[k] for k in real]); s = np.array([same[k] for k in real])
                    pv, pw, nv, nw = v[s], W[s], v[~s], W[~s]
                    if pw.sum() and nw.sum(): bs.append((((pv[:, None] > nv) + .5 * (pv[:, None] == nv)) * pw[:, None] * nw).sum() / (pw.sum() * nw.sum()))
                mean = lambda f: np.mean([S[k] for k in real if f(k)]); rate = lambda f: np.mean([ps[k] for k in real if f(k)]); q = np.percentile(bs, [2.5, 97.5])
                print(f"           {m:18s} {mean(lambda k: same[k]):.2f}  {mean(lambda k: not same[k]):.2f}       {np.mean(null):.2f}      | {rate(lambda k: not same[k]):.2f}          {rate(lambda k: same[k]):.2f} | {a:.2f} [{q[0]:.2f}, {q[1]:.2f}]")
