"""R1-X-1d (FINDINGS 2026-12-16): PPMI-SVD donor into GPT-2 small L6 (Chen GPT-2 setting), container CPU fp32.
Writes decision scores; r1x_chen2_ppmi.py --score combines them with R1-X-1b results.json (trained, Bgt).
    python3 experiments/r1x_chen2_ppmi.py --out runs/r1x-chen-gpt2-ppmi
    python3 experiments/r1x_chen2_ppmi.py --out runs/r1x-chen-gpt2-ppmi --score runs/r1x-chen-gpt2/results.json
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import r1x_chen as C
from experiments.r1x_chen2_score import fast_auc
from lab import floors, models


def log(*a):
    print(time.strftime("%H:%M:%S"), "[ppmi2]", *a, flush=True)


def build(out, a_name, la):
    import pyarrow.parquet as pq
    os.makedirs(out, exist_ok=True)
    m, tok = models.load(a_name, device="cpu", dtype=torch.float32); m.eval()
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    texts = pq.read_table(os.path.join(C.DATA, "Skylion007__openwebtext/plain_text/train-00000-of-00080.parquet")) \
        .column("text").to_pylist()[4200:24200]
    ids = [np.array(tok(t)["input_ids"], dtype=np.int64) for t in texts]
    E, info = floors.ppmi_vectors(ids, len(tok)); log("ppmi", info)
    S, n = 0, 0
    docs = C.owt_docs()[:C.N_FIT_DOCS]
    for d in range(0, len(docs), 8):
        b = C.enc(tok, docs[d:d + 8], C.CTX_FIT); mask = b["attention_mask"].bool()
        with torch.no_grad():
            a = m(**b, output_hidden_states=True).hidden_states[la][mask].double()
        p = torch.tensor(E[b["input_ids"][mask].numpy()])
        z = torch.cat([a, p, torch.ones(len(a), 1, dtype=torch.float64)], 1); S = S + z.T @ z; n += len(a)
    st = C.fit_stitch((S / n).numpy(), m.config.hidden_size, 1.0); log(f"stitch {st['loss_init']:.4f} -> {st['loss']:.4f}")
    tr, te, tasks = C.probe_tasks()

    def pool_A(txts):
        acc = []
        for i in range(0, len(txts), 32):
            b = C.enc(tok, txts[i:i + 32], C.CTX_PROBE); msk = b["attention_mask"].double()[..., None]
            with torch.no_grad():
                h = m(**b, output_hidden_states=True).hidden_states[la].double()
            acc.append(((h * msk).sum(1) / msk.sum(1)).numpy())
        return np.concatenate(acc)

    def pool_P(txts):
        return np.array([E[tok(t, truncation=True, max_length=C.CTX_PROBE)["input_ids"]].mean(0) for t in txts])
    Atr, Ate, Ptr, Pte = pool_A(tr), pool_A(te), pool_P(tr), pool_P(te); log("pooled")
    res = dict(info=info, stitch=dict(loss_init=st["loss_init"], loss=st["loss"]), tasks={})
    for (name, itr, ytr, ite, yte) in tasks:
        pa = C.fit_probe(Atr[itr], ytr); X = Pte[ite] @ st["P_dn"] + st["b_dn"]
        pdir = C.fit_probe(Ptr[itr], ytr)
        res["tasks"][name] = {"y": yte.tolist(), "dec:A_cpu": pa.decision_function(Ate[ite]).tolist(),
                              "dec:ppmi": pa.decision_function(X).tolist(), "acc:ppmi": float((pa.predict(X) == yte).mean()),
                              "acc:direct_ppmi": float((pdir.predict(Pte[ite]) == yte).mean())}
        log(name, round(fast_auc(yte, np.array(res["tasks"][name]["dec:ppmi"])), 3))
    json.dump(res, open(os.path.join(out, "ppmi.json"), "w"))


def score(out, ref):
    P = json.load(open(os.path.join(out, "ppmi.json")))["tasks"]; R = json.load(open(ref))["probe"]
    rows = {}
    for t in P:
        y = np.array(R[t]["y"]); assert y.tolist() == P[t]["y"], t
        rows[t] = {k: fast_auc(y, np.array(R[t][f"dec:{k}"])) for k in ("Bgt", "trained", "emb", "A")}
        rows[t]["ppmi"] = fast_auc(y, np.array(P[t]["dec:ppmi"])); rows[t]["A_cpu"] = fast_auc(y, np.array(P[t]["dec:A_cpu"]))
    m = {k: float(np.mean([r[k] for r in rows.values()])) for k in rows[next(iter(rows))]}
    E = {k: (m[k] - 0.5) / (m["Bgt"] - 0.5) for k in ("trained", "emb", "ppmi")}
    s = dict(mean_auc=m, E_auc=E, ratio_ppmi=E["ppmi"] / E["trained"], ratio_emb=E["emb"] / E["trained"],
             prediction_met=bool(E["ppmi"] / E["trained"] >= 0.8), kill=bool(E["ppmi"] / E["trained"] < 0.5),
             acc_ppmi=float(np.mean([P[t]["acc:ppmi"] for t in P])), acc_direct_ppmi=float(np.mean([P[t]["acc:direct_ppmi"] for t in P])))
    json.dump(dict(summary=s, tasks=rows), open(os.path.join(out, "score.json"), "w"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--score")
    ap.add_argument("--a", default="gpt2"); ap.add_argument("--la", type=int, default=6)
    a = ap.parse_args()
    score(a.out, a.score) if a.score else build(a.out, a.a, a.la)
