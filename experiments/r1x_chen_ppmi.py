"""R1-X-1c (FINDINGS 2026-12-16): corpus-statistics donor (PPMI-SVD static token vectors) for the Chen Pythia setting.

  counts   OWT shard docs 4200..24199 (disjoint from fit 0..3999 and CE 4000..4199), Pythia tokenizer, top-20k ids,
           symmetric window 5
  vectors  PPMI (context smoothing 0.75), truncated SVD k=256, U * sqrt(S); ids outside the vocabulary -> 0
  stitch   loss (3), alpha 1, exact optimum on moments of [a (70m L3), ppmi(token), 1] over the same fit docs
  probes   same tasks; A probe applied to T_dn(pooled PPMI); direct probe on pooled PPMI; AUC and accuracy

    python3 experiments/r1x_chen_ppmi.py runs/r1x-chen
"""
import json, os, sys, time, warnings
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import r1x_chen as C
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
V, WIN, K = 20000, 5, 256


def log(*a):
    print(time.strftime("%H:%M:%S"), "[ppmi]", *a, flush=True)


def main(run):
    import pyarrow.parquet as pq
    texts = pq.read_table(os.path.join(C.DATA, "Skylion007__openwebtext/plain_text/train-00000-of-00080.parquet")) \
        .column("text").to_pylist()[4200:24200]
    A, tok = C.load(C.A_NAME)
    ids = [np.array(tok(t, truncation=True, max_length=2048)["input_ids"], dtype=np.int64) for t in texts]
    freq = np.bincount(np.concatenate(ids), minlength=len(tok))
    top = np.argsort(-freq)[:V]; remap = -np.ones(len(tok), dtype=np.int64); remap[top] = np.arange(V)
    log(f"tokenised {len(ids)} docs, {sum(map(len, ids))} tokens; vocab coverage {freq[top].sum() / freq.sum():.3f}")
    M = sp.csr_matrix((V, V), dtype=np.float64)
    buf = []
    for n, x in enumerate(ids):
        r = remap[x]
        for d in range(1, WIN + 1):
            a, b = r[:-d], r[d:]; ok = (a >= 0) & (b >= 0)
            buf.append(a[ok] * V + b[ok]); buf.append(b[ok] * V + a[ok])
        if n % 2000 == 1999 or n == len(ids) - 1:
            codes = np.concatenate(buf); buf = []
            u, c = np.unique(codes, return_counts=True)
            M = M + sp.csr_matrix((c.astype(np.float64), (u // V, u % V)), shape=(V, V))
    tot = M.sum(); rs = np.asarray(M.sum(1)).ravel(); cs = np.asarray(M.sum(0)).ravel() ** 0.75; cs = cs / cs.sum()
    Mc = M.tocoo()
    pmi = np.log(Mc.data * 1.0 / tot) - np.log(rs[Mc.row] / tot) - np.log(cs[Mc.col])
    keep = pmi > 0
    PP = sp.csr_matrix((pmi[keep], (Mc.row[keep], Mc.col[keep])), shape=(V, V))
    U, S, _ = svds(PP, k=K); vec = U * np.sqrt(S)
    E = np.zeros((len(tok), K)); E[top] = vec
    log(f"PPMI nnz {PP.nnz}, SVD done")

    # moments with A over the same fit docs
    docs = C.owt_docs()[:C.N_FIT_DOCS]
    S_ = 0; n = 0
    for i in range(0, len(docs), 8):
        b = C.enc(tok, docs[i:i + 8], C.CTX_FIT); mask = b["attention_mask"].bool()
        a = C.hidden(A, b, C.LA)[mask].double()
        p = torch.tensor(E[b["input_ids"][mask].numpy()])
        z = torch.cat([a, p, torch.ones(len(a), 1, dtype=torch.float64)], 1); S_ = S_ + z.T @ z; n += len(a)
    st = C.fit_stitch((S_ / n).numpy(), A.config.hidden_size, 1.0)
    log(f"stitch loss {st['loss_init']:.4f} -> {st['loss']:.4f}")

    tr, te, tasks = C.probe_tasks()
    P = dict(np.load(os.path.join(run, "cache", "pooled.npz")))

    def pool(txts):
        out = []
        for t in txts:
            x = tok(t, truncation=True, max_length=C.CTX_PROBE)["input_ids"]; out.append(E[x].mean(0))
        return np.array(out)
    Ptr, Pte = pool(tr), pool(te)
    res = {"tasks": {}}
    for (name, itr, ytr, ite, yte) in tasks:
        pa = C.fit_probe(P["A|tr"][itr], ytr); pb = C.fit_probe(P["trained|tr"][itr], ytr)
        X = Pte[ite] @ st["P_dn"] + st["b_dn"]
        pdir = C.fit_probe(Ptr[itr], ytr)
        res["tasks"][name] = dict(
            auc_Bgt=float(roc_auc_score(yte, pb.decision_function(P["trained|te"][ite]))),
            auc_ppmi=float(roc_auc_score(yte, pa.decision_function(X))), acc_ppmi=float((pa.predict(X) == yte).mean()),
            acc_direct_ppmi=float((pdir.predict(Pte[ite]) == yte).mean()))
    T = res["tasks"]; m = lambda k: float(np.mean([T[t][k] for t in T]))  # noqa: E731
    ex = json.load(open(os.path.join(run, "extra.json")))["summary"]
    E_ppmi = (m("auc_ppmi") - 0.5) / (m("auc_Bgt") - 0.5)
    res["summary"] = dict(auc_ppmi=m("auc_ppmi"), acc_ppmi=m("acc_ppmi"), acc_direct_ppmi=m("acc_direct_ppmi"),
                          E_auc_ppmi=E_ppmi, ratio_auc_ppmi=E_ppmi / ex["E_auc"]["trained"],
                          ref_E_auc=ex["E_auc"], stitch_loss=st["loss"])
    json.dump(res, open(os.path.join(run, "ppmi.json"), "w"), indent=1)
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
