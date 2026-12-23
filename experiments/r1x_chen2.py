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
        if dev == "mps":  # 2026-12-23 (operational): release the cache of earlier batches (it grew to 12 GB and made the Mac swap)
            torch.mps.empty_cache()
        with torch.no_grad():
            return m(**{k: v.to(dev) for k, v in b.items()}, output_hidden_states=True).hidden_states

    A, tok = load(args.a); B, _ = load(args.b)
    # 2026-12-17 (operational, no change to data or statistics): random-init models are loaded only for their own
    # pooling / moments pass and freed afterwards (all five resident at once made the Mac run ~14x slower).
    R = {k: (lambda k=k: load(f"rand{k}:{args.b}")[0]) for k in (1, 2, 3)}
    groups = [("B", lambda: B, [("trained", args.lb), ("emb", 0)])] + \
             [(f"rand{k}", R[k], [(f"rand{k}", args.lb)]) for k in (1, 2, 3)]

    # pooled probe states
    pool_path = os.path.join(out, "cache", "pooled.npz")
    pools = dict(np.load(pool_path)) if os.path.exists(pool_path) else {}
    jobs = [("A", lambda: A, [("A", args.la)])] + groups
    for _, getm, kl in jobs:
        todo = [(k, l) for k, l in kl if f"{k}|te" not in pools]
        if not todo:
            continue
        m = getm()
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
        m = None

    # moments. 2026-12-17 (operational): one donor model at a time (A + that model resident), partial sums
    # checkpointed every 25 batches so a killed job resumes; same documents, same sums as before.
    mom_path = os.path.join(out, "cache", "moments.npz")
    part_path = os.path.join(out, "cache", "moments_partial.npz")
    if os.path.exists(mom_path):
        z = np.load(mom_path); Ms = {k: z[k] for k in z.files if k != "_n"}; ntok = int(z["_n"])
    else:
        S, done, ntok = {}, [], None
        if os.path.exists(part_path):
            z = np.load(part_path, allow_pickle=False)
            S = {k[2:]: torch.from_numpy(z[k]) for k in z.files if k.startswith("S:")}
            done = [str(x) for x in z["done"]] if "done" in z.files else []
            ntok = int(z["ntok"]) if int(z["ntok"]) > 0 else None
            start, cur = int(z["next_i"]), str(z["cur"])
            log(f"moments resume: done {done}, {cur} at doc {start}")
        else:
            start, cur = 0, ""
        for gname, getm, kl in groups:
            if gname in done:
                continue
            m = getm(); i0 = start if gname == cur else 0
            if gname != cur:
                for k, _ in kl:
                    S.pop(k, None)
            n_g, t0 = 0 if i0 == 0 else None, time.time()
            n_g = n_g if n_g is not None else int(z["ntok_g"])
            for i in range(i0, len(fit_docs), 8):
                b = C.enc(tok, fit_docs[i:i + 8], C.CTX_FIT); mask = b["attention_mask"].bool()
                a = fwd(A, b)[args.la].float().cpu()[mask].double()
                hs = fwd(m, b)
                for k, l in kl:
                    bb = hs[l].float().cpu()[mask].double()
                    zz = torch.cat([a, bb, torch.ones(len(a), 1, dtype=torch.float64)], 1)
                    S[k] = S.get(k, 0) + zz.T @ zz
                n_g += len(a)
                CK = int(os.environ.get("R1X_CKPT", 25))
                if (i // 8) % CK == CK - 1:
                    np.savez(part_path, done=np.array(done), cur=np.array(gname), next_i=np.array(i + 8),
                             ntok=np.array(ntok or 0), ntok_g=np.array(n_g), **{f"S:{k}": v.numpy() for k, v in S.items()})
                if os.environ.get("R1X_STOP_AT") == f"{gname}:{i + 8}":  # resume test only
                    raise SystemExit("debug stop")
                if (i // 8) % 50 == 0:
                    log(f"moments [{gname}] {i + 8}/{len(fit_docs)} docs, {n_g} tokens ({time.time() - t0:.0f}s)")
            assert ntok is None or ntok == n_g, (ntok, n_g)
            ntok = n_g; done.append(gname)
            np.savez(part_path, done=np.array(done), cur=np.array(""), next_i=np.array(0), ntok=np.array(ntok),
                     ntok_g=np.array(0), **{f"S:{k}": v.numpy() for k, v in S.items()})
            if gname != "B":
                del m
            log(f"moments [{gname}] done ({time.time() - t0:.0f}s)")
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
