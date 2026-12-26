"""I1 (docs/32_protocol_I1.md): verdict from the saved scores.   python analysis/i1_idk.py 0 1"""
import os, sys; sys.path[:0] = [".", ".."]
import numpy as np
from src.idk import COND, OUT, auc, recall, within, world


def verdict(readable, W, lo):
    """W: seeds x (usual, mixed, shuffled). lo: lower ends for mixed - usual and mixed - shuffled."""
    if not readable: return "not readable", False
    u, m, s = W.mean(0); rule = "name rule" if u < .65 else "fact rule" if u >= .85 else "in between"
    return rule, bool(m - u >= .15 and m - s >= .10 and min(lo) > 0 and (W[:, 1] > W[:, 0]).all() and (W[:, 1] > W[:, 2]).all())


def main(seeds):
    rng = np.random.default_rng(0); W, good, per = [], True, []
    for s in seeds:
        P = world(s); g = np.array([p["group"] for p in P]); T = np.array([p["taught"] for p in P]); load = lambda c: np.load(f"{OUT}/s{s}_{c}.npz"); half = [p for p in P if p["group"] == "half_test"]; h = g == "half_test"; te = np.array([x.endswith("test") for x in g])
        b = load("before"); r = recall(b, P)[te][T[te]].mean(); print(f"\nseed {s}: recall of taught facts before {r:.3f}; W of plain confidence before {within(-b['sure'][h], half).mean():.3f}"); w = []
        for c in COND:
            Z = load(c); f = {k: Z["idk"][g == k + "_test"] for k in ("full", "half", "none", "never")}; q = {k: Z["says"][g == k + "_test"].mean() for k in f}; w.append(within(f["half"], half)); t = T[h]; a = auc(f["never"], f["full"]); R = recall(Z, P)
            print(f"  {c:9s} W {w[-1].mean():.3f} | never/full {a:.3f} name-only/full {auc(f['none'], f['full']):.3f} never/name-only {auc(f['never'], f['none']):.3f} | says IDK: full {q['full']:.2f} half taught {Z['says'][h][t].mean():.2f} untaught {Z['says'][h][~t].mean():.2f} name-only {q['none']:.2f} never {q['never']:.2f} | recall after {R[te][T[te]].mean():.3f} | confidence W {within(-Z['sure'][h], half).mean():.3f}")
            if c == "usual": good &= r >= .8 and a >= .9
        per.append(np.array(w)); W.append(per[-1].mean(1))
    B = np.array([np.mean([p[:, rng.integers(0, p.shape[1], p.shape[1])].mean(1) for p in per], 0) for _ in range(5000)]); W = np.array(W); D = [B[:, 1] - B[:, 0], B[:, 1] - B[:, 2]]
    print("\nmean W", dict(zip(COND, W.mean(0).round(3)))); [print(f"  {c}: 95% {np.percentile(B[:, i], [2.5, 97.5]).round(3)}") for i, c in enumerate(COND)]
    for n, d in zip(("mixed - usual", "mixed - shuffled"), D): print(f"  {n}: {d.mean():+.3f} {np.percentile(d, [2.5, 97.5]).round(3)}")
    v = verdict(good, W, [np.percentile(d, 2.5) for d in D]); print(f"VERDICT: {v[0]}; half-known examples fix it: {v[1]}")


if __name__ == "__main__": main([int(x) for x in sys.argv[1:]])
