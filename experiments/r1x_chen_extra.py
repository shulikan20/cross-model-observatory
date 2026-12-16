"""R1-X-1 exploratory extras (FINDINGS 2026-12-16, after stage 2): (1) AUC-based E for every donor (threshold-free;
added after stage 1 showed offset-only failures, D-055); (2) a GLOBAL token-shuffle floor, computed exactly from the
stage-1 moments: under a uniformly random permutation over all fit tokens the expected cross moment E[a b_perm^T] is
mu_a mu_b^T, so the shuffled stitch is fitted on moments with the cross block replaced by the outer product of means.
The pre-registered 'shuf' floor permuted tokens within each batch of 8 documents, which keeps batch-level (topical)
co-variation; this is the diagnosed cause of its high ratio.

    python3 experiments/r1x_chen_extra.py runs/r1x-chen
"""
import json, os, sys, warnings
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.r1x_chen import fit_probe, fit_stitch, probe_tasks

warnings.filterwarnings("ignore")


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def main(run):
    P = dict(np.load(os.path.join(run, "cache", "pooled.npz")))
    st = {k: dict(np.load(os.path.join(run, "cache", f"stitch_{k}_a1.npz"))) for k in
          ("trained", "emb", "shuf", "rand1", "rand2", "rand3")}
    z = np.load(os.path.join(run, "cache", "moments_stage1.npz")); M = z["trained"].copy()
    da = 512; db = M.shape[0] - da - 1
    mu_a, mu_b = M[:da, -1], M[da:da + db, -1]
    M[:da, da:da + db] = np.outer(mu_a, mu_b); M[da:da + db, :da] = M[:da, da:da + db].T
    g = fit_stitch(M, da, 1.0)
    st["gshuf"] = g
    _, _, tasks = probe_tasks()
    out = {"tasks": {}}
    for (name, itr, ytr, ite, yte) in tasks:
        pa = fit_probe(P["A|tr"][itr], ytr)
        pb = fit_probe(P["trained|tr"][itr], ytr)
        r = {"A": auc(yte, pa.decision_function(P["A|te"][ite])),
             "Bgt": auc(yte, pb.decision_function(P["trained|te"][ite]))}
        acc = {}
        for k, s in st.items():
            src = "trained" if k in ("shuf", "gshuf") else k
            X = P[f"{src}|te"][ite] @ s["P_dn"] + s["b_dn"]
            r[k] = auc(yte, pa.decision_function(X)); acc[k] = float((pa.predict(X) == yte).mean())
        out["tasks"][name] = {"auc": r, "acc": acc}
    T = out["tasks"]
    mean = lambda m, k: float(np.mean([T[t][m][k] for t in T]))  # noqa: E731
    Eauc = lambda k: (mean("auc", k) - 0.5) / (mean("auc", "Bgt") - 0.5)  # noqa: E731
    out["summary"] = {"auc": {k: mean("auc", k) for k in T[next(iter(T))]["auc"]},
                      "E_auc": {k: Eauc(k) for k in st}, "acc_gshuf": mean("acc", "gshuf")}
    out["summary"]["ratio_auc"] = {k: out["summary"]["E_auc"][k] / out["summary"]["E_auc"]["trained"] for k in st}
    rp = np.mean([out["summary"]["E_auc"][f"rand{i}"] for i in (1, 2, 3)])
    out["summary"]["ratio_auc"]["rand_pooled"] = float(rp / out["summary"]["E_auc"]["trained"])
    json.dump(out, open(os.path.join(run, "extra.json"), "w"), indent=1)
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
