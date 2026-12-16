"""E3 (D-049): information vs learned format vs causal use over training, on the greater-than task.

Prompt: "<frame with century C and start year CYY> ... C" -> the model should put probability on years > YY.
Variable: the start year's two digits YY (00-99; one token in the GPT-NeoX tokenizer). State: residual at the YY token.

Measures per checkpoint and layer (frames split train / val / test; 'eval' = val or test):
  M1 identity  100-way nearest-centroid accuracy of YY on eval frames, centroids from train frames (cosine).
  M2 format    held-out-value, held-out-frame R^2 of a ridge map state -> YY (5 folds over YY values; fit on train
               frames, scored on eval frames). Linear magnitude code that generalises to unseen years and contexts.
  M4 behaviour corrected greater-than score on eval frames: mean_Y [P(>Y) - P(<Y)] - [(99-Y) - Y]/100 over YY tokens.
  M5 use       interchange along the rank-1 magnitude direction u (ridge weight on train frames, all values) at the YY
               position and layer l: h += (u.h_src - u.h_base) u. Score = mean over pairs of
               [s(p_patched, Y') - s(p_base, Y')] / [s(p_src, Y') - s(p_base, Y')], pairs with |denominator| >= 0.2,
               where s(p, Y) = P(>Y) - P(<Y). Controls: full-state patch at the same position (reference), and a random
               unit direction with the same shift size (norm-matched).

    python3 -m experiments.p2_e3_format --models pythia160m@step0,pythia160m --split val --out runs/p2-e3-sens
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lab import models

FRAMES = {  # (template with {C}{Y} start and {C} end, century)
    "train": [("The war lasted from the year {C}{Y} to the year {C}", "17"),
              ("The expedition began in the year {C}{Y} and ended in the year {C}", "18"),
              ("The king ruled from {C}{Y} until {C}", "16"),
              ("The bridge was built between {C}{Y} and {C}", "19")],
    "val": [("The drought went on from the year {C}{Y} to the year {C}", "15"),
            ("The company operated from {C}{Y} through {C}", "18")],
    "test": [("The festival ran from the year {C}{Y} to the year {C}", "17"),
             ("The museum was closed from {C}{Y} until {C}", "19")],
}
FRACS = [0.0, 0.25, 0.5, 0.75, 1.0]


def build(tok, frames):
    """-> list of (ids, yy_pos, Y, frame_idx); drops prompts whose CCYY does not split as century + YY."""
    yy_ids = [tok(f"{y:02d}", add_special_tokens=False).input_ids[0] for y in range(100)]
    out = []
    for fi, (tpl, C) in enumerate(frames):
        for Y in range(100):
            text = tpl.format(C=C, Y=f"{Y:02d}")
            ids = tok(text).input_ids
            try:
                p = ids.index(yy_ids[Y])
            except ValueError:
                continue
            if tok.decode(ids[p - 1]).strip() != C:
                continue
            out.append((ids, p, Y, fi))
    return out, yy_ids


@torch.no_grad()
def run(model, items, yy_ids, layers, hook=None, bs=50):
    """-> states [n, len(layers), d] at YY position, probs [n, 100] over YY tokens at last position."""
    H, P = [], []
    for i in range(0, len(items), bs):
        ch = items[i:i + bs]
        T = max(len(x[0]) for x in ch)
        ids = torch.zeros((len(ch), T), dtype=torch.long); mask = torch.zeros_like(ids)
        for k, (x, *_r) in enumerate(ch):
            ids[k, :len(x)] = torch.tensor(x); mask[k, :len(x)] = 1
        dev = next(model.parameters()).device
        o = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), output_hidden_states=True)
        for k, (x, p, *_r) in enumerate(ch):
            H.append(np.stack([o.hidden_states[l][k, p].float().cpu().numpy() for l in layers]))
            pr = o.logits[k, len(x) - 1].float().softmax(-1).cpu()[yy_ids].numpy()
            P.append(pr / pr.sum())
    return np.stack(H).astype(np.float64), np.stack(P)


def s_score(p, Y):
    return p[Y + 1:].sum() - p[:Y].sum()


def ridge_fit(X, y, lam=1.0):
    mx, my = X.mean(0), y.mean()
    Xc = X - mx
    G = Xc.T @ Xc if X.shape[0] > X.shape[1] else None
    # dual form (n < d typical): w = Xc^T (Xc Xc^T + lam' I)^-1 (y - my)
    K = Xc @ Xc.T
    a = np.linalg.solve(K + lam * np.trace(K) / len(K) * np.eye(len(K)), y - my)
    w = Xc.T @ a
    return w, mx, my


def measures(Htr, Ytr, Hev, Yev, Fev):
    L = Htr.shape[1]
    out = dict(M1=[], M2=[])
    for l in range(L):
        Xtr, Xev = Htr[:, l], Hev[:, l]
        # M1: centroids from train frames
        C = np.stack([Xtr[Ytr == y].mean(0) if (Ytr == y).any() else np.full(Xtr.shape[1], np.nan) for y in range(100)])
        ok = ~np.isnan(C).any(1)
        Cn = C[ok] / np.linalg.norm(C[ok], axis=1, keepdims=True)
        mu = Xtr.mean(0)
        Cn = (C[ok] - mu); Cn /= np.linalg.norm(Cn, axis=1, keepdims=True)
        Z = Xev - mu; Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
        pred = np.arange(100)[ok][np.argmax(Z @ Cn.T, 1)]
        out["M1"].append(float((pred == Yev).mean()))
        # M2: 5 folds over values
        folds = np.arange(100) % 5
        rng = np.random.default_rng(0); rng.shuffle(folds)
        yhat = np.full(len(Yev), np.nan)
        for k in range(5):
            tr = folds[Ytr] != k; ev = folds[Yev] == k
            w, mx, my = ridge_fit(Xtr[tr], Ytr[tr].astype(float))
            yhat[ev] = (Xev[ev] - mx) @ w + my
        r2 = 1 - np.sum((yhat - Yev) ** 2) / np.sum((Yev - Yev.mean()) ** 2)
        out["M2"].append(float(r2))
    return out


def interchange(model, items_ev, yy_ids, layer_idx, layers, u, n_pairs, rng, kind):
    """Patch the YY-position residual at hidden_states[layer] (= output of block layer-1; layer 0 = embeddings)."""
    blocks = models.blocks(model) if hasattr(models, "blocks") else model.gpt_neox.layers
    l = layers[layer_idx]
    idx = rng.choice(len(items_ev), size=(n_pairs, 2))
    scores = []
    for a, b in idx:
        base, src = items_ev[a], items_ev[b]
        if abs(base[2] - src[2]) < 20:
            continue
        hb, pb = run(model, [base], yy_ids, [l])
        hs, ps = run(model, [src], yy_ids, [l])
        hb, hs = hb[0, 0], hs[0, 0]
        if kind == "full":
            new = hs
        else:
            d = u if kind == "dir" else rng.standard_normal(len(u))
            d = d / np.linalg.norm(d)
            shift = (u / np.linalg.norm(u)) @ (hs - hb)
            new = hb + shift * d
        delta = torch.tensor(new - hb, dtype=torch.float32)
        pos = base[1]

        def fh(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            h[:, pos] += delta.to(h.device, h.dtype)
            return out

        def pre(mod, args):
            (x,) = args[:1]
            x = x.clone(); x[:, pos] += delta.to(x.device, x.dtype)
            return (x,) + tuple(args[1:])

        if l == 0:
            hdl = blocks[0].register_forward_pre_hook(pre)
        else:
            hdl = blocks[l - 1].register_forward_hook(fh)
        try:
            _, pp = run(model, [base], yy_ids, [0])
        finally:
            hdl.remove()
        Yp = src[2]
        den = s_score(ps[0], Yp) - s_score(pb[0], Yp)
        if abs(den) < 0.2:
            continue
        scores.append((s_score(pp[0], Yp) - s_score(pb[0], Yp)) / den)
    return float(np.mean(scores)) if scores else float("nan"), len(scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-pairs", type=int, default=60)
    ap.add_argument("--cleanup-steps", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name in a.models.split(","):
        path = os.path.join(a.out, name.replace("@", "_") + f".{a.split}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(name)
        model.eval()
        L = models.n_layers(model)
        layers = sorted({int(round(f * L)) for f in FRACS})
        tr, yy_ids = build(tok, FRAMES["train"])
        ev, _ = build(tok, FRAMES[a.split])
        Htr, _ = run(model, tr, yy_ids, layers)
        Hev, Pev = run(model, ev, yy_ids, layers)
        Ytr = np.array([x[2] for x in tr]); Yev = np.array([x[2] for x in ev]); Fev = np.array([x[3] for x in ev])
        res = dict(model=name, split=a.split, layers=layers, n_train=len(tr), n_eval=len(ev))
        res.update(measures(Htr, Ytr, Hev, Yev, Fev))
        res["M4"] = float(np.mean([s_score(Pev[i], Yev[i]) - ((99 - Yev[i]) - Yev[i]) / 100 for i in range(len(ev))]))
        res["M5"] = {}
        rng = np.random.default_rng(1)
        for li, l in enumerate(layers):
            if l == L:  # HF's last hidden state is after the final norm; patching the block output would not match it
                continue
            w, _, _ = ridge_fit(Htr[:, li], Ytr.astype(float))
            r = {}
            for kind in ("full", "dir", "rand"):
                r[kind] = interchange(model, ev, yy_ids, li, layers, w, a.n_pairs, np.random.default_rng(1), kind)
            res["M5"][str(l)] = r
        res["seconds"] = time.time() - t0
        json.dump(res, open(path, "w"), indent=1)
        print(name, json.dumps({k: res[k] for k in ("layers", "M1", "M2", "M4")}),
              {l: {k: round(v[0], 2) for k, v in r.items()} for l, r in res["M5"].items()}, flush=True)
        del model
        if a.cleanup_steps and "@step" in name:
            drop_step(name)


def drop_step(name):
    """Delete this checkpoint revision from the local HF cache (my own download; keeps the container under quota)."""
    from huggingface_hub import scan_cache_dir
    hf_id = models.resolve(name)[0]; step = name.split("@")[1]
    info = scan_cache_dir()
    revs = [r.commit_hash for repo in info.repos if repo.repo_id == hf_id for r in repo.revisions if step in r.refs]
    if revs:
        info.delete_revisions(*revs).execute()


if __name__ == "__main__":
    main()
