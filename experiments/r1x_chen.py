"""R1-X-1 (D-053): faithful reproduction of Chen, Merullo, Stolfo & Pavlick (arXiv 2506.06609, NeurIPS 2025),
dense-probe transfer pythia-70m-deduped.L3 <-> pythia-160m-deduped.L4, then R1 floors (FINDINGS 2026-12-16).

Stitch: T_up(a) = a P_up + b_up (512->768), T_dn(b) = b P_dn + b_dn (768->512), loss (3) of the paper:
  MSE(T_up a, b) + MSE(T_dn b, a) + alpha MSE(T_dn T_up a, a) + alpha MSE(T_up T_dn b, b)
over OpenWebText tokens (docs truncated to 512 tokens). Because the loss is a polynomial in the parameters whose data
dependence is only through second moments of [a, b, 1], we accumulate those moments (float64) and minimise the
exact full-data loss (disclosed deviation: exact optimum instead of 2 epochs of minibatch Adam; init at the alpha=0
least-squares solution).

Probes: sklearn StandardScaler + LogisticRegression (C by 5-fold CV on train) on states mean-pooled over non-padding
tokens (context 128). Transfer: probe fitted on A's pooled states, applied to T_dn(pooled donor states); pooling
commutes with the affine map.

  stage 1: A=70m.L3, B=160m.L4 trained; fidelity CE (A, B, A->B, B->A, A->B->A, B->A->B); probes A / Bgt / transfer.
  stage 2: donors replacing B: rand1..3:160m L4, emb:160m (hidden_states[0]), shuf:160m L4 (stitch fit on
           within-batch token-permuted pairs). Same fit tokens, loss and probes.

    python3 -m experiments.r1x_chen --stage 1 --out runs/r1x-chen
    python3 -m experiments.r1x_chen --stage 2 --out runs/r1x-chen
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lab import models

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "cache", "r1x_data")
A_NAME, B_NAME, LA, LB = "pythia70m-dd", "pythia160m-dd", 3, 4
CTX_FIT, CTX_PROBE = 512, 128
N_FIT_DOCS, N_CE_DOCS = 4000, 200
N_TR, N_TE = 500, 250
if os.environ.get("R1X_SMOKE"):
    N_FIT_DOCS, N_CE_DOCS, N_TR, N_TE = 40, 8, 30, 15  # per class side, per task


def log(*a):
    print(time.strftime("%H:%M:%S"), "[r1x]", *a, flush=True)


# ---------------------------------------------------------------- data
def owt_docs():
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(DATA, "Skylion007__openwebtext/plain_text/train-00000-of-00080.parquet"))
    return t.column("text").to_pylist()[: N_FIT_DOCS + N_CE_DOCS]


def probe_tasks(seed=0):
    """-> texts_tr, texts_te (lists), tasks: list of (name, idx_tr, y_tr, idx_te, y_te)."""
    rng = np.random.default_rng(seed)
    tr_texts, te_texts, tasks = [], [], []

    def add_pool(dtr, dte, lab_col, classes, name, text_col="text", task_classes=None):
        """one-vs-rest tasks for each class in `classes`; pool = balanced over classes."""
        o_tr, o_te = len(tr_texts), len(te_texts)
        ptr, pte = [], []
        for c in classes:
            ptr.append(dtr[dtr[lab_col] == c].sample(n=N_TR, random_state=int(rng.integers(1e9))))
            pte.append(dte[dte[lab_col] == c].sample(n=N_TE, random_state=int(rng.integers(1e9))))
        ptr, pte = pd.concat(ptr), pd.concat(pte)
        tr_texts.extend(ptr[text_col].tolist()); te_texts.extend(pte[text_col].tolist())
        ltr, lte = ptr[lab_col].to_numpy(), pte[lab_col].to_numpy()
        for c in (task_classes or classes):
            def bal(lab, n, off):
                pos = np.where(lab == c)[0]; neg = rng.choice(np.where(lab != c)[0], size=len(pos), replace=False)
                idx = np.concatenate([pos, neg]); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
                return idx + off, y
            itr, ytr = bal(ltr, N_TR, o_tr); ite, yte = bal(lte, N_TE, o_te)
            tasks.append((f"{name}:{c}", itr, ytr, ite, yte))

    ag_tr = pd.read_parquet(os.path.join(DATA, "fancyzhx__ag_news/data/train-00000-of-00001.parquet"))
    ag_te = pd.read_parquet(os.path.join(DATA, "fancyzhx__ag_news/data/test-00000-of-00001.parquet"))
    add_pool(ag_tr, ag_te, "label", [0, 1, 2, 3], "ag_news")

    bb = pd.read_parquet(os.path.join(DATA, "LabHC__bias_in_bios/data/test-00000-of-00001-5598c840ce8de1ee.parquet"))
    msk = rng.random(len(bb)) < 0.6
    add_pool(bb[msk], bb[~msk], "profession", [21, 19, 2, 18], "bias_in_bios", text_col="hard_text")

    am = pd.read_parquet(os.path.join(DATA, "canrager__amazon_reviews_mcauley_1and5/data/test-00000-of-00001.parquet"))
    msk = rng.random(len(am)) < 0.6
    add_pool(am[msk], am[~msk], "category", [1, 2, 3], "amazon_cat")
    am2 = am[am.category.isin([1, 2, 3])]
    m2 = rng.random(len(am2)) < 0.6
    add_pool(am2[m2], am2[~m2], "rating", [5.0, 1.0], "amazon_sent", task_classes=[5.0])  # rating 5 vs 1

    li_tr = pd.read_csv(os.path.join(DATA, "papluca__language-identification/train.csv"))
    li_te = pd.read_csv(os.path.join(DATA, "papluca__language-identification/test.csv"))
    add_pool(li_tr, li_te, "labels", ["en", "de", "fr", "es"], "lang")
    return tr_texts, te_texts, tasks


# ---------------------------------------------------------------- model access
def load(name):
    m, tok = models.load(name, device="cpu", dtype=torch.float32)  # bf16 degrades Pythia (D-054)
    tok.padding_side = "right"  # GPT-NeoX positions ignore the mask; right padding keeps real tokens unaffected
    return m, tok


def enc(tok, texts, ctx):
    return tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=ctx)


@torch.no_grad()
def hidden(m, batch, layer):
    out = m(**batch, output_hidden_states=True)
    return out.hidden_states[layer].float()


# ---------------------------------------------------------------- moments + stitch
def accumulate(donors, docs, a_model, a_tok, bs=8):
    """donors: dict name -> (model, layer, shuffle). Returns moments S[name] = sum z z^T, z = [a, b, 1] (float64)."""
    S, n = {}, 0
    rng = torch.Generator().manual_seed(0)
    for i in range(0, len(docs), bs):
        texts = docs[i:i + bs]
        ba = enc(a_tok, texts, CTX_FIT)
        mask = ba["attention_mask"].bool()
        a = hidden(a_model, ba, LA)[mask].double()
        hs_cache = {}  # one forward per distinct donor model per batch
        for nm, (m, layer, shuf) in donors.items():
            if id(m) not in hs_cache:
                with torch.no_grad():
                    hs_cache[id(m)] = m(**ba, output_hidden_states=True).hidden_states
            b = hs_cache[id(m)][layer].float()[mask].double()  # same tokenizer (Pythia family): same token ids
            if shuf:
                b = b[torch.randperm(len(b), generator=rng)]
            z = torch.cat([a, b, torch.ones(len(a), 1, dtype=torch.float64)], 1)
            S[nm] = S.get(nm, 0) + z.T @ z
        del hs_cache
        n += len(a)
        if (i // bs) % 50 == 0:
            log(f"moments {i + len(texts)}/{len(docs)} docs, {n} tokens")
    return {k: (v / n).numpy() for k, v in S.items()}, n


def fit_stitch(M, da, alpha, iters=500):
    """M: normalised moment matrix of z=[a(da), b(db), 1]. Exact minimisation of loss (3)."""
    M = torch.tensor(M)
    db = M.shape[0] - da - 1
    ia = list(range(da)) + [da + db]; ib = list(range(da, da + db)) + [da + db]
    Saa, Sbb, Sab = M[ia][:, ia], M[ib][:, ib], M[ia][:, ib]  # augmented with constant
    ya, yb = list(range(da)), list(range(da, da + db))

    def ols(Sxx, Sxy):
        return torch.linalg.solve(Sxx + 1e-8 * torch.eye(len(Sxx), dtype=Sxx.dtype) * Sxx.diagonal().mean(), Sxy)

    Wup = ols(Saa, Sab[:, :db]).contiguous().clone().requires_grad_(True)      # (da+1, db)
    Wdn = ols(Sbb, Sab.T[:, :da]).contiguous().clone().requires_grad_(True)    # (db+1, da)

    def mse(W, Sxx, Sxy, Syy, dy):  # E||x~ W - y||^2 / dy
        return (torch.trace(W.T @ Sxx @ W) - 2 * torch.trace(W.T @ Sxy) + torch.trace(Syy)) / dy

    def loss():
        Saa_y, Sbb_y = Saa[:da, :da], Sbb[:db, :db]
        l = mse(Wup, Saa, Sab[:, :db], Sbb_y, db) + mse(Wdn, Sbb, Sab.T[:, :da], Saa_y, da)
        if alpha > 0:
            col_a = torch.eye(da + 1, dtype=M.dtype)[:, -1:]  # a~ -> 1
            col_b = torch.eye(db + 1, dtype=M.dtype)[:, -1:]  # b~ -> 1
            Maba = torch.cat([Wup, col_a], 1) @ Wdn            # a~ -> T_dn(T_up a)
            Mbab = torch.cat([Wdn, col_b], 1) @ Wup            # b~ -> T_up(T_dn b)
            l = l + alpha * (mse(Maba, Saa, Saa[:, :da], Saa_y, da) + mse(Mbab, Sbb, Sbb[:, :db], Sbb_y, db))
        return l

    l0 = float(loss().detach())
    if alpha > 0:
        opt = torch.optim.LBFGS([Wup, Wdn], lr=1, max_iter=iters, history_size=50, tolerance_grad=1e-12,
                                tolerance_change=1e-14, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad(); l = loss(); l.backward(); return l
        opt.step(closure)
    l1 = float(loss())
    Wup, Wdn = Wup.detach().numpy(), Wdn.detach().numpy()
    return dict(P_up=Wup[:-1], b_up=Wup[-1], P_dn=Wdn[:-1], b_dn=Wdn[-1], loss_init=l0, loss=l1)


# ---------------------------------------------------------------- CE fidelity
@torch.no_grad()
def ce_eval(A, B, tok, st, docs, bs=4):
    """next-token CE (nats/token) over docs for A, B and the four stitched compositions."""
    Pu, bu, Pd, bd = (torch.tensor(st[k], dtype=torch.float32) for k in ("P_up", "b_up", "P_dn", "b_dn"))
    up = lambda x: x @ Pu + bu
    dn = lambda x: x @ Pd + bd
    tot = {k: 0.0 for k in ("A", "B", "A>B", "B>A", "A>B>A", "B>A>B")}; ntok = 0

    def run_with(m, layer, repl, batch):
        def pre(mod, args, kwargs):
            if args:
                return (repl.to(args[0].dtype),) + tuple(args[1:]), kwargs
            kwargs["hidden_states"] = repl.to(kwargs["hidden_states"].dtype); return args, kwargs
        h = models.blocks(m)[layer].register_forward_pre_hook(pre, with_kwargs=True)
        try:
            return m(**batch).logits.float()
        finally:
            h.remove()

    def ce(logits, batch):
        ids, msk = batch["input_ids"], batch["attention_mask"]
        lp = torch.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:, None])[..., 0]
        mm = msk[:, 1:].bool()
        return float(-(lp[mm]).sum()), int(mm.sum())

    for i in range(0, len(docs), bs):
        batch = enc(tok, docs[i:i + bs], CTX_FIT)
        oa = A(**batch, output_hidden_states=True); ob = B(**batch, output_hidden_states=True)
        a3, b4 = oa.hidden_states[LA].float(), ob.hidden_states[LB].float()
        for k, lg in (("A", oa.logits.float()), ("B", ob.logits.float()),
                      ("A>B", run_with(B, LB, up(a3), batch)), ("B>A", run_with(A, LA, dn(b4), batch)),
                      ("A>B>A", run_with(A, LA, dn(up(a3)), batch)), ("B>A>B", run_with(B, LB, up(dn(b4)), batch))):
            s, n = ce(lg, batch); tot[k] += s
        ntok += n
    return {k: v / ntok for k, v in tot.items()}


# ---------------------------------------------------------------- probes
@torch.no_grad()
def pooled(m, tok, texts, layers, bs=32):
    """per layer: mean over non-padding tokens, and the mean excluding position 0 (secondary)."""
    out = {l: ([], []) for l in layers}
    for i in range(0, len(texts), bs):
        b = enc(tok, texts[i:i + bs], CTX_PROBE)
        hs = m(**b, output_hidden_states=True).hidden_states
        msk = b["attention_mask"].double()[..., None]; m0 = msk.clone(); m0[:, 0] = 0
        for l in layers:
            h = hs[l].double()
            out[l][0].append(((h * msk).sum(1) / msk.sum(1)).numpy())
            out[l][1].append(((h * m0).sum(1) / m0.sum(1).clamp(min=1)).numpy())
    return {l: (np.concatenate(a), np.concatenate(b)) for l, (a, b) in out.items()}


def fit_probe(X, y, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    g = GridSearchCV(pipe, {"logisticregression__C": [0.01, 0.1, 1, 10]}, cv=5)
    g.fit(X, y)
    return g.best_estimator_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--out", default="runs/r1x-chen")
    ap.add_argument("--alphas", default="1,0")
    args = ap.parse_args()
    out = os.path.join(ROOT, args.out); os.makedirs(out, exist_ok=True)
    alphas = [float(x) for x in args.alphas.split(",")]
    torch.set_num_threads(os.cpu_count() or 4)

    docs = owt_docs(); fit_docs, ce_docs = docs[:N_FIT_DOCS], docs[N_FIT_DOCS:]
    tr, te, tasks = probe_tasks()
    log(f"probe texts tr {len(tr)} te {len(te)}, tasks {len(tasks)}")
    A, tok = load(A_NAME)

    pool_path = os.path.join(out, "cache", "pooled.npz")
    os.makedirs(os.path.dirname(pool_path), exist_ok=True)
    pools = dict(np.load(pool_path)) if os.path.exists(pool_path) else {}

    def get_pool(m, keys_layers):
        todo = [(k, l) for k, l in keys_layers if f"{k}|tr" not in pools]
        if not todo:
            return
        t0 = time.time()
        ptr, pte = pooled(m, tok, tr, [l for _, l in todo]), pooled(m, tok, te, [l for _, l in todo])
        for k, l in todo:
            pools[f"{k}|tr"], pools[f"{k}|tr0"] = ptr[l]
            pools[f"{k}|te"], pools[f"{k}|te0"] = pte[l]
        np.savez(pool_path, **pools); log(f"pooled {[k for k, _ in todo]} ({time.time() - t0:.0f}s)")
    get_pool(A, [("A", LA)])

    if args.stage == 1:
        B, _ = load(B_NAME)
        donors = {"trained": (B, LB, False)}
        get_pool(B, [("trained", LB)])
    else:
        B, _ = load(B_NAME)
        donors = {"emb": (B, 0, False), "shuf": (B, LB, True)}
        get_pool(B, [("emb", 0), ("trained", LB)])
        for k in (1, 2, 3):
            R, _ = load(f"rand{k}:{B_NAME}")
            donors[f"rand{k}"] = (R, LB, False)
            get_pool(R, [(f"rand{k}", LB)])
        pools["shuf|tr"], pools["shuf|te"] = pools["trained|tr"], pools["trained|te"]
        pools["shuf|tr0"], pools["shuf|te0"] = pools["trained|tr0"], pools["trained|te0"]

    mom_path = os.path.join(out, "cache", f"moments_stage{args.stage}.npz")
    if os.path.exists(mom_path):
        z = np.load(mom_path); Ms = {k: z[k] for k in z.files if k != "_n"}; ntok = int(z["_n"])
    else:
        t0 = time.time()
        Ms, ntok = accumulate(donors, fit_docs, A, tok)
        np.savez(mom_path, _n=ntok, **Ms); log(f"moments done: {ntok} tokens ({time.time() - t0:.0f}s)")

    da = A.config.hidden_size
    res = {"stage": args.stage, "n_fit_tokens": ntok, "n_fit_docs": len(fit_docs), "alphas": alphas, "stitch": {},
           "ce": {}, "probe": {}}
    for nm, M in Ms.items():
        for al in alphas:
            t0 = time.time()
            st = fit_stitch(M, da, al)
            key = f"{nm}|a{al:g}"
            np.savez(os.path.join(out, "cache", f"stitch_{key.replace('|', '_')}.npz"), **{k: v for k, v in st.items()
                                                                                          if isinstance(v, np.ndarray)})
            res["stitch"][key] = {"loss_init": st["loss_init"], "loss": st["loss"]}
            log(f"stitch {key}: loss {st['loss_init']:.4f} -> {st['loss']:.4f} ({time.time() - t0:.0f}s)")
            if args.stage == 1 and nm == "trained":
                t0 = time.time()
                res["ce"][key] = ce_eval(A, B, tok, st, ce_docs)
                log(f"CE {key}: {json.dumps({k: round(v, 3) for k, v in res['ce'][key].items()})} ({time.time() - t0:.0f}s)")
            for pk in ("", "0"):  # all tokens (primary) / excluding position 0 (secondary)
                for (tname, itr, ytr, ite, yte) in tasks:
                    r = res["probe"].setdefault(f"{tname}|pool{pk or 'all'}", {"y": yte.tolist()})
                    if "A" not in r:
                        pa = fit_probe(pools[f"A|tr{pk}"][itr], ytr)
                        r["A"] = (pa.predict(pools[f"A|te{pk}"][ite]) == yte).astype(int).tolist()
                        r["_probeA"] = pa
                        if args.stage == 1:
                            pb = fit_probe(pools[f"trained|tr{pk}"][itr], ytr)
                            r["Bgt"] = (pb.predict(pools[f"trained|te{pk}"][ite]) == yte).astype(int).tolist()
                    pa = r["_probeA"]
                    if "dec:A" not in r:  # decision scores (D-055: AUC added after stage 1, exploratory)
                        r["dec:A"] = pa.decision_function(pools[f"A|te{pk}"][ite]).tolist()
                        if args.stage == 2:  # self-contained: trained transfer + Bgt from the stage-1 stitch
                            stt = dict(np.load(os.path.join(out, "cache", "stitch_trained_a1.npz")))
                            Xt = pools[f"trained|te{pk}"][ite] @ stt["P_dn"] + stt["b_dn"]
                            r["dec:transfer:trained|a1"] = pa.decision_function(Xt).tolist()
                            r["transfer:trained|a1"] = (pa.predict(Xt) == yte).astype(int).tolist()
                            pb = fit_probe(pools[f"trained|tr{pk}"][itr], ytr)
                            r["dec:Bgt"] = pb.decision_function(pools[f"trained|te{pk}"][ite]).tolist()
                            r["Bgt"] = (pb.predict(pools[f"trained|te{pk}"][ite]) == yte).astype(int).tolist()
                    Xd = pools[f"{nm}|te{pk}"][ite] @ st["P_dn"] + st["b_dn"]
                    r[f"transfer:{key}"] = (pa.predict(Xd) == yte).astype(int).tolist()
                    r[f"dec:transfer:{key}"] = pa.decision_function(Xd).tolist()
                    if f"direct:{nm}" not in r:
                        pd_ = fit_probe(pools[f"{nm}|tr{pk}"][itr], ytr)
                        r[f"direct:{nm}"] = (pd_.predict(pools[f"{nm}|te{pk}"][ite]) == yte).astype(int).tolist()
                        r[f"dec:direct:{nm}"] = pd_.decision_function(pools[f"{nm}|te{pk}"][ite]).tolist()
    for r in res["probe"].values():
        r.pop("_probeA", None)
    for tk, r in res["probe"].items():
        if tk.endswith("poolall"):
            log(tk, {k: round(float(np.mean(v)), 3) for k, v in r.items() if k != "y" and not k.startswith("dec:")})
    json.dump(res, open(os.path.join(out, f"stage{args.stage}.json"), "w"))
    log("done")


if __name__ == "__main__":
    main()
