"""Exploratory, after S4's verdict: all thirteen models on the same facts, ordered by accuracy with real names.   python analysis/s4_level.py"""
import glob, sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np
from s4_verdict import rows, table
from src.twins import whole
from t1_pairs import tokenizer
W, _ = whole(tokenizer()); T = {}
for f in sorted(glob.glob("runs/S3_invent/*.npz")):
    n = f.split("/")[-1]; a, b = dict(np.load(f"runs/S2_swap/{n}")), dict(np.load(f)); m = b["word"] != -2; T[n[:-4].split("__")[1].split("@")[0]] = rows(*[np.concatenate([a[k], b[k][m]]) for k in ("lp", "fact", "word")], W)
for f in glob.glob("runs/S4_larger/*.npz"): h = f.split("/")[-1][:-4].replace("__", "/"); T[h.split("/")[1]] = table(h)
ids = None
for u, X in T.values(): g = set(u[~np.isnan(X[:, 3])]); ids = g if ids is None else ids & g
ids = np.array(sorted(ids)); M = {k: X[np.isin(u, ids)] for k, (u, X) in T.items()}; print(len(ids), "facts common to all models"); L = sorted(M, key=lambda k: M[k][:, 0].mean())
for k in L: r = M[k].mean(0); print(f"{k:28s} real {r[0]:.3f} | one word swapped {r[1]:.3f} | invented {r[3]:.3f} | invented, other answer {r[4]:.3f} | needs the exact name {r[0] - r[1]:.3f}")
R = np.array([M[k].mean(0) for k in L]); x = R[:, 0]
for n, c in (("one word swapped", 1), ("invented", 3)):
    lo, hi = x < .42, x >= .42; print(n, "slope per point of real accuracy: all", round(np.polyfit(x, R[:, c], 1)[0], 2), "| below .42", round(np.polyfit(x[lo], R[lo, c], 1)[0], 2), lo.sum(), "models | from .42", round(np.polyfit(x[hi], R[hi, c], 1)[0], 2), hi.sum(), "models")
P = {"c4": ("DataDecide-c4-90M", "DataDecide-c4-1B"), "dolma": ("DataDecide-dolma1_7-90M", "DataDecide-dolma1_7-1B"), "fineweb-edu": ("DataDecide-fineweb-edu-90M", "DataDecide-fineweb-edu-1B"), "pythia": ("pythia-160m", "pythia-1.4b"), "SmolLM2": ("SmolLM2-360M", "SmolLM2-1.7B"), "Qwen .5-1.5": ("Qwen2.5-0.5B", "Qwen2.5-1.5B"), "Qwen 1.5-3": ("Qwen2.5-1.5B", "Qwen2.5-3B")}
for k, (a, b) in P.items(): d = (M[b] - M[a]).mean(0); print(f"{k:12s} from {M[a][:, 0].mean():.3f} gain {d[0]:.3f} share: one word {d[1] / d[0]:.2f}, invented {d[3] / d[0]:.2f}")
