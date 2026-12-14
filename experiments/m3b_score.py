"""M3b scorer: error detection with item difficulty held fixed (FINDINGS 2026-12-14 M3b).

Difficulty = out-of-fold prediction of the question-only narrator probe (narr_q|0.5).
Within-stratum AUROC = AUROC inside each quintile of that prediction, weighted by n
(strata with only one class are skipped). Stacking = 5-fold logistic on [self_mean, logit(p_signal)].
"""
import json, sys
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

run = sys.argv[1] if len(sys.argv) > 1 else "runs/m3b-narrator"
d = json.load(open(f"{run}/result.json"))
y = np.array([r["correct"] for r in d["rows"]], int)
P = {k: np.array(v, float) for k, v in d["preds"].items()}
P["self_mean"] = np.array([r["conf_mean"] for r in d["rows"]], float)
diff = P["narr_q|0.5"]
edges = np.quantile(diff, [0.2, 0.4, 0.6, 0.8])
strat = np.digitize(diff, edges)


def within(p):
    tot, w = 0.0, 0
    for s in range(5):
        m = strat == s
        if len(set(y[m])) < 2:
            continue
        tot += roc_auc_score(y[m], p[m]) * m.sum(); w += m.sum()
    return tot / w


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def stack(*cols):
    X = np.column_stack(cols)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    q = cross_val_predict(LogisticRegression(max_iter=2000), X, y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, q), within(q)


print(f"n {len(y)} accuracy {y.mean():.3f}; per-stratum accuracy",
      [round(float(y[strat == s].mean()), 2) for s in range(5)])
out = {}
for k in ["self_mean", "narr_q|0.5", "narr_qa|0.5", "narr_qa|0.9", "doer_st|0.5", "doer_st|0.9"]:
    out[k] = dict(auc=float(roc_auc_score(y, P[k])), within=float(within(P[k])))
for k in ["doer_st|0.5", "narr_qa|0.5"]:
    a, w = stack(P["self_mean"], logit(P[k]))
    out[f"self+{k}"] = dict(auc=float(a), within=float(w))
for k, v in out.items():
    print(f"{k:22s} auc {v['auc']:.3f} within-difficulty {v['within']:.3f}")
s = out["self_mean"]
print("R1 (state probe detects errors beyond difficulty better than self):",
      out["doer_st|0.5"]["within"] >= s["within"] + 0.03)
print("R2 (stacking state onto self helps):", out["self+doer_st|0.5"]["auc"] >= s["auc"] + 0.02)
print("R3 (narrator text adds to self):", out["self+narr_qa|0.5"]["auc"] >= s["auc"] + 0.02)
json.dump(out, open(f"{run}/score.json", "w"), indent=1)
