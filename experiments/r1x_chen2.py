"""R1-X-1 confirmatory (FINDINGS 2026-12-16): Chen et al.'s second ungated setting, gpt2-small L6 <-> gpt2-medium L10
(paper Table 1), with the pre-registered primary metric AUC and floors: random-init B (3 seeds), B's embedding output
(hidden_states[0] = token + position embedding for GPT-2), and a GLOBAL token shuffle (exact: cross moment = mu_a mu_b^T).
Same stitch objective and probes as experiments/r1x_chen.py (shared helpers). Runs on MPS/CPU; moments in float64 on CPU.

    python3 -u -m experiments.r1x_chen2 --out runs/r1x-chen-gpt2
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lab import models
from experiments import r1x_chen as C

ROOT = C.ROOT


def log(*a):
    print(time.strftime("%H:%M:%S"), "[r1x2]", *a, flush=True)


def ensure_data():
    from huggingface_hub import hf_hub_download
    for r, f in [("Skylion007/openwebtext", "plain_text/train-00000-of-00080.parquet"),
                 ("fancyzhx/ag_news", "data/test-00000-of-00001.parquet"), ("fancyzhx/ag_news", "data/train-00000-of-00001.parquet"),
                 ("LabHC/bias_in_bios", "data/test-00000-of-00001-5598c840ce8de1ee.parquet"),
                 ("canrager/amazon_reviews_mcauley_1and5", "data/test-00000-of-00001.parquet"),
                 ("papluca/language-identification", "test.csv"), ("papluca/language-identification", "train.csv")]:
        if not os.path.exists(os.path.join(C.DATA, r.replace("/", "__"), f)):
            hf_hub_download(r, f, repo_type="dataset", local_dir=os.path.join(C.DATA, r.replace("/", "__")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="gpt2"); ap.add_argument("--b", default="gpt2-medium")
    ap.add_argument("--la", type=int, default=6); ap.add_argument("--lb", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = os.path.join(ROOT, args.out); os.makedirs(os.path.join(out, "cache"), exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    C.LA, C.LB = args.la, args.lb  # ce_eval reads the module constants
    ensure_data()
    docs = C.owt_docs(); fit_docs, ce_docs = docs[:C.N_FIT_DOCS], docs[C.N_FIT_DOCS:]
    tr, te, tasks = C.probe_tasks()

    def load(name):
        m, tok = models.load(name, device=dev, dtype=torch.float32)
        tok.padding_side = "right"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        return m, tok

    def fwd(m, b):
        with torch.no_grad():
            return m(**{k: v.to(dev) for k, v in b.items()}, output_hidden_states=True).hidden_states

    A, tok = load(args.a); B, _ = load(args.b)
    R = {k: load(f"rand{k}:{args.b}")[0] for k in (1, 2, 3)}
    donors = {"trained": (B, args.lb), "emb": (B, 0), **{f"rand{k}": (R[k], args.lb) for k in (1, 2, 3)}}

    # pooled probe states
    pool_path = os.path.join(out, "cache", "pooled.npz")
    pools = dict(np.load(pool_path)) if os.path.exists(pool_path) else {}
    jobs = [("A", A, [("A", args.la)]), ("B", B, [("trained", args.lb), ("emb", 0)])] + \
           [(f"rand{k}", R[k], [(f"rand{k}", args.lb)]) for k in (1, 2, 3)]
    for _, m, kl in jobs:
        todo = [(k, l) for k, l in kl if f"{k}|te" not in pools]
        if not todo:
            continue
        t0 = time.time()
        for split, texts in (("tr", tr), ("te", te)):
            acc = {k: [] for k, _ in todo}
            for i in range(0, len(texts), 32):
                b = C.enc(tok, texts[i:i + 32], C.CTX_PROBE)
                hs = fwd(m, b); msk = b["attention_mask"].double()[..., None]
                for k, l in todo:
                    h = hs[l].double().cpu() if dev == "cpu" else hs[l].float().cpu().double()
                    acc[k].append(((h * msk).sum(1) / msk.sum(1)).numpy())
            for k, _ in todo:
                pools[f"{k}|{split}"] = np.concatenate(acc[k])
        np.savez(pool_path, **pools); log(f"pooled {[k for k, _ in todo]} ({time.time() - t0:.0f}s)")

    # moments (all donors share each batch; one forward per distinct model)
    mom_path = os.path.join(out, "cache", "moments.npz")
    if os.path.exists(mom_path):
        z = np.load(mom_path); Ms = {k: z[k] for k in z.files if k != "_n"}; ntok = int(z["_n"])
    else:
        S, ntok, t0 = {}, 0, time.time()
        for i in range(0, len(fit_docs), 8):
            b = C.enc(tok, fit_docs[i:i + 8], C.CTX_FIT); mask = b["attention_mask"].bool()
            a = fwd(A, b)[args.la].float().cpu()[mask].double()
            cache = {}
            for nm, (m, l) in donors.items():
                if id(m) not in cache:
                    cache[id(m)] = fwd(m, b)
                bb = cache[id(m)][l].float().cpu()[mask].double()
                z = torch.cat([a, bb, torch.ones(len(a), 1, dtype=torch.float64)], 1)
                S[nm] = S.get(nm, 0) + z.T @ z
            ntok += len(a)
            if (i // 8) % 50 == 0:
                log(f"moments {i + 8}/{len(fit_docs)} docs, {ntok} tokens ({time.time() - t0:.0f}s)")
        Ms = {k: (v / ntok).numpy() for k, v in S.items()}
        np.savez(mom_path, _n=ntok, **Ms)
    da = A.config.hidden_size
    G = Ms["trained"].copy(); db = G.shape[0] - da - 1
    G[:da, da:da + db] = np.outer(G[:da, -1], G[da:da + db, -1]); G[da:da + db, :da] = G[:da, da:da + db].T
    Ms["gshuf"] = G

    res = {"a": args.a, "b": args.b, "la": args.la, "lb": args.lb, "n_fit_tokens": ntok, "stitch": {}, "ce": {}, "probe": {}}
    st = {}
    for nm, M in Ms.items():
        st[nm] = C.fit_stitch(M, da, 1.0)
        res["stitch"][nm] = {"loss_init": st[nm]["loss_init"], "loss": st[nm]["loss"]}
        log(f"stitch {nm}: {st[nm]['loss_init']:.4f} -> {st[nm]['loss']:.4f}")
    if dev == "cpu":
        res["ce"] = C.ce_eval(A, B, tok, st["trained"], ce_docs)
    else:  # ce_eval builds CPU tensors; run it on CPU copies
        res["ce"] = C.ce_eval(A.cpu(), B.cpu(), tok, st["trained"], ce_docs); A.to(dev); B.to(dev)
    log("CE", {k: round(v, 3) for k, v in res["ce"].items()})
    for (tname, itr, ytr, ite, yte) in tasks:
        pa = C.fit_probe(pools["A|tr"][itr], ytr); pb = C.fit_probe(pools["trained|tr"][itr], ytr)
        r = {"y": yte.tolist(), "dec:A": pa.decision_function(pools["A|te"][ite]).tolist(),
             "dec:Bgt": pb.decision_function(pools["trained|te"][ite]).tolist()}
        r["A"] = (pa.predict(pools["A|te"][ite]) == yte).astype(int).tolist()
        r["Bgt"] = (pb.predict(pools["trained|te"][ite]) == yte).astype(int).tolist()
        for nm, s in st.items():
            src = "trained" if nm == "gshuf" else nm
            X = pools[f"{src}|te"][ite] @ s["P_dn"] + s["b_dn"]
            r[f"dec:{nm}"] = pa.decision_function(X).tolist(); r[nm] = (pa.predict(X) == yte).astype(int).tolist()
        for nm in ("emb", "rand1", "rand2", "rand3"):
            pd_ = C.fit_probe(pools[f"{nm}|tr"][itr], ytr)
            r[f"direct:{nm}"] = (pd_.predict(pools[f"{nm}|te"][ite]) == yte).astype(int).tolist()
        res["probe"][tname] = r
        log(tname, {k: round(float(np.mean(v)), 3) for k, v in r.items() if not k.startswith(("dec:", "y"))})
    json.dump(res, open(os.path.join(out, "results.json"), "w"))
    log("done")


if __name__ == "__main__":
    main()
