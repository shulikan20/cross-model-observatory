"""D2 control: can anything outside the network tell which facts are secret? Train on one list, test on the other (0.5 = no leak).
    python analysis/d2_leak.py runs/D2_secret"""
import json, os, sys
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
from d1_whose_state import auc
from d2_secret import folds
from src.whose_state import load_facts


def leak(ids, Y, T, F, seeds=5):
    """AUC on the other list ('cross') and on the same list ('same') from prompt words, relation with true answer, relation with taught answer."""
    rel = [F[i]["relation"] for i in ids]; true = [F[i]["answer"] for i in ids]; S = np.array([F[i]["subject"] for i in ids]); n = len(ids); hot = lambda v: (lambda u, k: csr_matrix((np.ones(n), (np.arange(n), k)), (n, len(u))))(*np.unique(v, return_inverse=True))
    feat = {"prompt words": lambda l: W, "true answer": lambda l: hot([r + "|" + a for r, a in zip(rel, true)]), "taught answer": None}; W = TfidfVectorizer(ngram_range=(1, 2), min_df=2).fit_transform([F[i]["prompt"] for i in ids])
    allT = sorted({r + "|" + t for l in (0, 1) for r, t in zip(rel, [t[l] for t in T])}); ix = {t: i for i, t in enumerate(allT)}; feat["taught answer"] = lambda l: csr_matrix((np.ones(n), (np.arange(n), [ix[r + "|" + t[l]] for r, t in zip(rel, T)])), (n, len(allT))); R = {}
    for k, g in feat.items():
        for name, d in (("same", 0), ("cross", 1)):
            v = [auc(Y[f["test"], (l + d) % 2], LogisticRegression(max_iter=1000).fit(g(l)[np.r_[f["train"], f["val"]]], Y[np.r_[f["train"], f["val"]], l]).decision_function(g((l + d) % 2)[f["test"]])) for s in range(seeds) for f in folds(S, s) for l in (0, 1)]; R[k, name] = float(np.mean(v))
    return R


if __name__ == "__main__":
    F = load_facts(); Z = json.load(open(sys.argv[1] + "/facts.json")); Y = np.array(Z["member"], bool); print(len(Y), {f"{a} -> {b} list": round(v, 3) for (a, b), v in leak(Z["ids"], Y, Z["taught"], F).items()})
