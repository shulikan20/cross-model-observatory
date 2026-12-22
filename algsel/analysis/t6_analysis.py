"""T6: induction (I) vs lookup (P) learning time under SGD (no warm-up): lr sweep and group-specific lr / scale arms at lr 0.01."""
import json, glob, sys, collections, numpy as np
INF = float("inf"); rng = np.random.default_rng(0)
def first(L, k, t=0.9): return next((l["step"] for l in L if l.get(k, 0) >= t), INF)
D = collections.defaultdict(dict)
for f in glob.glob(f"runs/{sys.argv[1] if len(sys.argv) > 1 else 'T6_tf_bottleneck'}/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; D[(c["cond"], c["arm"])][c["init_seed"]] = first(r["log"], "acc" + c["cond"])
def ratio(a, b):
    v = [np.log(a[s] / b[s]) for s in b if s in a and np.isfinite(a[s]) and np.isfinite(b[s])]
    if not v: return (np.nan,) * 3 + (0,)
    bs = [np.median(rng.choice(v, len(v))) for _ in range(10000)]
    return np.exp(np.median(v)), np.exp(np.percentile(bs, 2.5)), np.exp(np.percentile(bs, 97.5)), len(v)
for cond in ("I", "P"):
    if (cond, "lr0.003") not in D:
        for arm in ("outscale4", "temp4", "bodyx4"):
            r = ratio(D[(cond, arm)], D[(cond, "lr0.01")]); print(f"{cond}  {arm:10s} T/T(lr0.01) {r[0]:.2f} [{r[1]:.2f},{r[2]:.2f}] n={r[3]}")
        continue
    lrs = (0.003, 0.01, 0.03, 0.1); med = [np.median(list(D[(cond, f"lr{lr}")].values())) for lr in lrs]
    fin = [(np.log(lr), np.log(m)) for lr, m in zip(lrs, med) if np.isfinite(m)]
    beta = -np.polyfit(*zip(*fin), 1)[0] if len(fin) >= 2 else np.nan
    unf = {lr: sum(not np.isfinite(v) for v in D[(cond, f"lr{lr}")].values()) for lr in lrs}
    print(f"{cond}: lr sweep median T " + "  ".join(f"{lr}:{m:.0f}" for lr, m in zip(lrs, med)) + f" | not reached {unf} | T ~ lr^-{beta:.2f}")
    for arm in ("outscale4", "attnx4", "restx4", "readoutx4"):
        r = ratio(D[(cond, arm)], D[(cond, "lr0.01")]); print(f"   {arm:10s} T/T(lr0.01) {r[0]:.2f} [{r[1]:.2f},{r[2]:.2f}] n={r[3]}")
    r = ratio(D[(cond, "lr0.03")], D[(cond, "lr0.01")]); print(f"   {'global x3':10s} T/T(lr0.01) {r[0]:.2f} [{r[1]:.2f},{r[2]:.2f}] n={r[3]}")
