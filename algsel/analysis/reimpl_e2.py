"""Independent re-implementation of E2's primary statistic from docs/04c_protocol_E2.md text only (no project imports)."""
import json, os, numpy as np
root = "runs/E2_main/raw"; runs = {}
for fn in os.listdir(root):
    with open(os.path.join(root, fn)) as fh: r = json.load(fh)
    c = r["cfg"]; runs.setdefault((c["arch"], c["width"], c["lin"]["alpha"], c["init_seed"]), {})[c["cond"]] = r["log"]
def arr(log, key): return np.array([e["step"] for e in log], float), np.array([e[key] for e in log], float)
def cross(log, key):
    s, v = arr(log, key); hit = np.nonzero(v >= 0.9)[0]; return s[hit[0]] if len(hit) else np.inf
def clock_pred(logB, target):
    s, c = arr(logB, "cB"); cum = np.concatenate([[0.0], np.cumsum(2 * c[:-1] * np.diff(s))])   # left Riemann sum
    hit = np.nonzero(cum >= target)[0]; return s[hit[0]] if len(hit) else np.inf
out = {}
for key, d in runs.items():
    if len(d) < 3: continue
    tp = cross(d["A"], "accA0"); tm = cross(d["mixed"], "accA0"); th = clock_pred(d["B"], tp) if np.isfinite(tp) else np.inf
    if np.isinf(tm) and np.isinf(th): continue
    out.setdefault(key[:3], []).append(np.log(min(tm, 20000) / min(th, 20000)))
for cell in sorted(out): print(cell, "n", len(out[cell]), "median R", round(float(np.median(out[cell])), 3))
