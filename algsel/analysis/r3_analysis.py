"""Analysis fixed in docs/14_protocol_R3.md.   python analysis/r3_analysis.py runs/R3_count"""
import glob, json, math, sys
import numpy as np


def threshold(ks, share):
    """Number of exceptions at which the share of conflict sentences following the hard rule reaches 0.5: monotone fit, linear in log k.
    Returns (value, None) or (None, 'below' | 'above') when it lies outside the tested range."""
    y = [float(v) for v in share]; w = [1] * len(y); b = [[v, 1] for v in y]
    out = []
    for v, n in b:  # pool adjacent violators
        out.append([v, n])
        while len(out) > 1 and out[-2][0] > out[-1][0]:
            v2, n2 = out.pop(); v1, n1 = out.pop(); out.append([(v1 * n1 + v2 * n2) / (n1 + n2), n1 + n2])
    y = [v for v, n in out for _ in range(n)]
    if y[0] >= .5:
        return None, "below"
    if y[-1] < .5:
        return None, "above"
    j = next(i for i, v in enumerate(y) if v >= .5); a, c = math.log(ks[j - 1]), math.log(ks[j])
    return math.exp(a + (c - a) * (.5 - y[j - 1]) / (y[j] - y[j - 1])), None


def slopes(rows):
    D, T, S = {}, {}, {}
    for x in rows:
        D.setdefault((x["easy"], x["hard"]), {}).setdefault(x["N"], {}).setdefault(x["k"], []).append(x["ev"][-1][2])
    for p, a in D.items():
        T[p] = {N: threshold(sorted(b), [np.mean(b[k]) for k in sorted(b)]) for N, b in sorted(a.items())}
        ok = [(math.log(N), math.log(t)) for N, (t, _) in T[p].items() if t]
        if len(ok) >= 2 and max(o[0] for o in ok) - min(o[0] for o in ok) > math.log(15):  # smallest and largest N both located
            S[p] = float(np.polyfit(*zip(*ok), 1)[0])
    return T, S


def verdict(s, draws=10000):
    if len(s) < 5:
        return "UNUSABLE", None
    r = np.random.default_rng(0); lo, hi = np.percentile(np.median(r.choice(s, (draws, len(s))), axis=1), [2.5, 97.5])
    return ("COUNT-LIKE" if hi <= .3 else "SHARE-LIKE" if lo >= .6 else "IN BETWEEN" if lo > .3 and hi < .6 else "UNDECIDED"), (round(float(lo), 2), round(float(hi), 2))


if __name__ == "__main__":
    c = json.load(open("configs/R3_count.json")); R = [json.loads(l) for f in glob.glob(sys.argv[1] + "/raw/*.jsonl") for l in open(f)]
    n = len(c["cells"]) * len(c["pairs"]) * len(c["seeds"]); assert len({(x["easy"], x["hard"], x["N"], x["k"], x["seed"]) for x in R}) == len(R) == n, (len(R), n)
    T, S = slopes(R); print("not fitted:", sum(not x["fitted"] for x in R), "of", len(R))
    for p in T:
        print(p, {N: (round(t, 1) if t else w) for N, (t, w) in T[p].items()}, "slope", round(S[p], 2) if p in S else None)
    s = np.array(list(S.values())); print("median slope", round(float(np.median(s)), 2) if len(s) else None, "VERDICT:", *verdict(s))
