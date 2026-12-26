"""Exploratory look after I1: are known facts refused because other facts about the person are missing, or because the model was less sure of them?"""
import sys; sys.path[:0] = [".", ".."]
import numpy as np
from src.idk import OUT, auc, recall, world
for s in (0, 1):
    P = world(s); g = np.array([p["group"] for p in P]); T = np.array([p["taught"] for p in P]); b = np.load(f"{OUT}/s{s}_before.npz"); ok = recall(b, P); F = (g == "full_test")[:, None] & T & ok; H = (g == "half_test")[:, None] & T & ok; U = (g == "half_test")[:, None] & ~T; O = np.repeat((g == "none_test")[:, None], 4, 1)
    miss = lambda m: np.log1p(-np.minimum(np.exp(b["sure"][m]), 1 - 1e-7)); print(f"\nseed {s}: chance of a wrong answer before step 2 (median, 90%): full {np.exp(np.percentile(miss(F), [50, 90])).round(4)}, half-known people {np.exp(np.percentile(miss(H), [50, 90])).round(4)}; the two sets by confidence, AUC {auc(b['sure'][F], b['sure'][H]):.3f}")
    for c in ("usual", "mixed", "shuffled"):
        Z = np.load(f"{OUT}/s{s}_{c}.npz"); y = Z["says"]; cut = np.percentile(np.r_[miss(F), miss(H)], [0, 20, 40, 60, 80, 100]); cut[-1] += 1; row = []
        for lo, hi in zip(cut, cut[1:]): f = y[F][(miss(F) >= lo) & (miss(F) < hi)]; h = y[H][(miss(H) >= lo) & (miss(H) < hi)]; row.append(f"{f.mean():.2f}/{h.mean():.2f} ({len(f)},{len(h)})")
        r = recall(Z, P); print(f"  {c:9s} known facts refused, full/half: {y[F].mean():.2f}/{y[H].mean():.2f}; by confidence, most sure first: {'  '.join(row)} | still right after step 2: {r[F].mean():.2f}/{r[H].mean():.2f} | unknown facts answered: half {1 - y[U].mean():.2f}, name only {1 - y[O].mean():.2f}")
