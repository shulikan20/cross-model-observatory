"""Score SM-1 (FINDINGS 2026-12-14 SM-1 expectations)."""
import glob
import json
import os
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-selfmon"


def cv_scores(X, y, seed=0):
    clf = make_pipeline(StandardScaler(), PCA(min(32, X.shape[1], len(y) // 3), random_state=seed),
                        LogisticRegression(C=0.1, max_iter=2000))
    return cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]


for f in sorted(glob.glob(os.path.join(run, "*.json"))):
    if f.endswith("config.json"):
        continue
    d = json.load(open(f)); m = d["model"]; R = d["rows"]
    Hs = np.load(os.path.join(run, f"{m}_states.npy")).astype(np.float64)
    y = np.array([r["correct"] for r in R]); conf = np.array([r["conf"] for r in R]); rep = np.array([r["report"] for r in R])
    acc = y.mean(); cap = np.mean([r["captured"] for r in R])
    print(f"{m}: n {len(R)}, accuracy {acc:.2f}, captured {cap:.2f}")
    if not 0.2 <= acc <= 0.8:
        print("   E0 not met (accuracy outside 0.2-0.8): signals not scored"); continue
    a_conf = roc_auc_score(y, conf); a_rep = roc_auc_score(y, rep)
    L = Hs.shape[1] - 1; best = (None, 0, 0)
    for fr in (0.5, 0.75, 1.0):
        l = int(round(fr * L)); X = Hs[:, l]
        a_st = roc_auc_score(y, cv_scores(X, y))
        a_both = roc_auc_score(y, cv_scores(np.c_[X, np.repeat(conf[:, None], 50, 1)], y))
        a_c = roc_auc_score(y, cv_scores(np.repeat(conf[:, None], 2, 1), y))
        print(f"   depth {fr}: state AUROC {a_st:.3f}; conf-only (CV) {a_c:.3f}; state+conf {a_both:.3f} (gain {a_both - a_c:+.3f})")
        if a_both - a_c > best[1]:
            best = (fr, a_both - a_c, a_st)
    wrong = ~y
    fix = np.mean([r["correct2"] for r in R if not r["correct"]]); dmg = np.mean([not r["correct2"] for r in R if r["correct"]])
    print(f"   conf AUROC {a_conf:.3f}; report AUROC {a_rep:.3f} (report vs conf Spearman "
          f"{__import__('scipy.stats', fromlist=['spearmanr']).spearmanr(rep, conf).correlation:+.2f})")
    print(f"   recheck: fixes {fix:.2f} of wrong items, breaks {dmg:.2f} of right ones")
    if best[0] is not None:  # within-condition check (pre-registered): gap sentence absent / present, separately
        l = int(round(best[0] * L))
        for nm, sel in (("no gap", np.array([r["gap"] == 0 for r in R])), ("gap", np.array([r["gap"] > 0 for r in R]))):
            if sel.sum() >= 40 and 5 <= y[sel].sum() <= sel.sum() - 5:
                ys, X = y[sel], Hs[sel, l]
                g = roc_auc_score(ys, cv_scores(np.c_[X, np.repeat(conf[sel][:, None], 50, 1)], ys)) - roc_auc_score(ys, cv_scores(np.repeat(conf[sel][:, None], 2, 1), ys))
                print(f"   within condition ({nm}, n {sel.sum()}, acc {ys.mean():.2f}): state+conf gain {g:+.3f}")
    O = best[1] >= 0.05; I = a_rep >= 0.65; M = fix - dmg >= 0.15
    print(f"   O observer beyond confidence {'met' if O else 'not met'} (best gain {best[1]:+.3f} at {best[0]}); "
          f"I interpreter {'met' if I else 'not met'}; M self-monitor {'met' if M else 'not met'}")
