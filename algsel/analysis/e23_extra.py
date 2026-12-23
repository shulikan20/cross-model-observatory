"""E23, two additions asked for by the critical review and fixed before any E23 result was seen (LOG 2026-12-23): without early learners; output-weight length."""
import json, glob, numpy as np
from e23_analysis import S, A, growth, t
D = {}
for f in glob.glob("runs/E23_helper_growth/raw/*.json"):
    r = json.load(open(f)); D[r["cfg"]["arm"], r["cfg"]["init_seed"]] = r
assert len(D) == 160
keep = [s for s in S if all(t(D[a, s]) > 400 for a in ("alone", "helper"))]; n = len(keep); B = np.random.default_rng(0).integers(0, n, (10000, n)); print(f"{n} of 40 not learned by step 400, alone and with the helper")
g = {a: np.array([growth(D[a, s]) for s in keep]) for a in ("alone", "helper")}; v = g["alone"] - g["helper"]; q = np.percentile(np.median(v[B], 1), [2.5, 97.5])
rq = np.median(g["helper"][B], 1) / np.median(g["alone"][B], 1); print(f"growth(alone) - growth(helper): {np.median(v):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}]; share {np.median(g['helper']) / np.median(g['alone']):.2f} [{np.percentile(rq, 2.5):.2f}, {np.percentile(rq, 97.5):.2f}]")
for a in A: print(f"{a:12s} output-weight length at 400 / start: x{np.exp(np.median([growth(D[a, s], 'a_norm') for s in S])):.2f}")
