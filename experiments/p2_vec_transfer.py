"""V-1 (D-049, P1): audit of steering-vector transfer through an affine stitch (Chen et al., NeurIPS 2025 style)
with untrained and embedding-only donors.

Donor A (Pythia-160M variants) -> recipient B (Pythia-410M). Both at depth 0.25.
  stitch     ridge map W: A-states -> B-states fit on generic text (bank sentences, arithmetic text, number sentences in
             frames disjoint from all E3 frames), all token positions except position 0, outlier tokens dropped.
  vector     A's year-magnitude direction: ridge readout w_A on E3 train-frame YY states; delta_A = 10 w_A / |w_A|^2
             (the shift that raises A's own readout by 10 years). Transferred: delta_B = delta_A @ W.
  steering   add k * delta_B at B's YY position at depth 0.25 for k in {-2,-1,1,2}; s(p, Y) = P(>Y) - P(<Y) over YY
             tokens. Slope b = least-squares slope of mean change in s vs k (expected negative: a larger implied start
             year leaves fewer years above it).
  references own: B's own delta_B (10 w_B/|w_B|^2); rand: random direction with |delta_B| of the trained transfer.
  score      ratio = b_donor / b_own.
Donors: 'pythia160m' (trained), 'rand<k>:pythia160m' (random init), 'pythia160m@step0' (true Pythia init),
'emb:pythia160m' (input embedding only, every layer), 'emb:rand1:pythia160m'.

    python3 -m experiments.p2_vec_transfer --split val --out runs/p2-vec-transfer-val
"""
import argparse, json, os, re, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lab import models
from experiments.p2_e3_format import FRAMES, build, ridge_fit, s_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIT_FRAMES = ["In {C}{Y} the town built a new mill.", "The letter is dated {C}{Y}.", "She was born in {C}{Y} near the coast.",
              "By {C}{Y} the road was finished.", "The census of {C}{Y} counted the farms.", "A storm hit the port in {C}{Y}."]
DONORS = ["pythia160m", "rand1:pythia160m", "rand2:pythia160m", "rand3:pythia160m", "pythia160m@step0",
          "emb:pythia160m", "emb:rand1:pythia160m"]
RECIPIENT = "pythia410m"
KS = [-2, -1, 1, 2]


def fit_texts():
    bank = [json.loads(l)["text"] for l in open(os.path.join(ROOT, "data", "stimuli", "bank_v1.jsonl"))]
    from experiments.p2_stitch import arith_texts
    rng = np.random.default_rng(0)
    nums = [f.format(C=str(rng.integers(15, 20)), Y=f"{rng.integers(0, 100):02d}") for f in FIT_FRAMES for _ in range(40)]
    ar = [t[0] if isinstance(t, tuple) else t for t in arith_texts(0)]
    return bank[:600] + ar + nums


@torch.no_grad()
def token_states(model, tok, texts, layer, emb, bs=32):
    X = []
    for i in range(0, len(texts), bs):
        ch = texts[i:i + bs]
        enc = [tok(t).input_ids for t in ch]
        T = max(map(len, enc))
        ids = torch.zeros((len(ch), T), dtype=torch.long); mask = torch.zeros_like(ids)
        for k, e in enumerate(enc):
            ids[k, :len(e)] = torch.tensor(e); mask[k, :len(e)] = 1
        dev = next(model.parameters()).device
        hs = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), output_hidden_states=True).hidden_states[0 if emb else layer]
        for k, e in enumerate(enc):
            X.append(hs[k, 1:len(e)].float().cpu().numpy())
    return np.concatenate(X).astype(np.float64)


@torch.no_grad()
def yy_states(model, items, layer, emb):
    out = []
    for ids, p, Y, fi in items:
        hs = model(input_ids=torch.tensor([ids], device=next(model.parameters()).device), output_hidden_states=True).hidden_states[0 if emb else layer]
        out.append(hs[0, p].float().cpu().numpy())
    return np.array(out, dtype=np.float64)


def load(name):
    emb = name.startswith("emb:")
    m, tok = models.load(name[4:] if emb else name)
    m.eval()
    L = models.n_layers(m)
    return m, tok, int(round(0.25 * L)), emb


@torch.no_grad()
def steer_slope(model, items, yy_ids, layer, delta, n=150, seed=0):
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(items), size=min(n, len(items)), replace=False)
    blk = models.blocks(model)[layer - 1]
    d = torch.tensor(delta, dtype=torch.float32)
    diffs = {k: [] for k in KS}
    for i in sel:
        ids, p, Y, _ = items[i]
        x = torch.tensor([ids], device=next(model.parameters()).device)
        base = model(input_ids=x).logits[0, -1].float().softmax(-1).cpu()[yy_ids].numpy(); base /= base.sum()
        s0 = s_score(base, Y)
        for k in KS:
            def fh(mod, inp, out, k=k):
                h = out[0] if isinstance(out, tuple) else out
                h[:, p] += (k * d).to(h.device, h.dtype)
                return out
            hdl = blk.register_forward_hook(fh)
            try:
                pr = model(input_ids=x).logits[0, -1].float().softmax(-1).cpu()[yy_ids].numpy()
            finally:
                hdl.remove()
            pr /= pr.sum()
            diffs[k].append(s_score(pr, Y) - s0)
    m = np.array([np.mean(diffs[k]) for k in KS]); k = np.array(KS, float)
    return float((k @ m) / (k @ k)), {str(kk): float(v) for kk, v in zip(KS, m)}


def outlier_mask(X, thr=10.0):
    n = np.linalg.norm(X, axis=1)
    return n < thr * np.median(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--donors", default=",".join(DONORS))
    ap.add_argument("--lam", type=float, default=1.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    texts = fit_texts()
    B, tokB, lB, _ = load(RECIPIENT)
    XB = token_states(B, tokB, texts, lB, False)
    trB, yy = build(tokB, FRAMES["train"]); ev, _ = build(tokB, FRAMES[a.split])
    HtrB = yy_states(B, trB, lB, False); Ytr = np.array([x[2] for x in trB], float)
    wB, _, _ = ridge_fit(HtrB, Ytr)
    dB_own = 10 * wB / (wB @ wB)
    res = dict(recipient=RECIPIENT, layer_B=lB, split=a.split, n_fit_tokens=int(len(XB)), donors={})
    b_own, m_own = steer_slope(B, ev, yy, lB, dB_own)
    res["own"] = dict(slope=b_own, curve=m_own, norm=float(np.linalg.norm(dB_own)))
    print("own", b_own, flush=True)
    for name in a.donors.split(","):
        t0 = time.time()
        A, tokA, lA, emb = load(name)
        assert tokA.get_vocab() == tokB.get_vocab(), "stitch assumes a shared tokenizer"
        XA = token_states(A, tokA, texts, lA, emb)
        assert len(XA) == len(XB)
        keep = outlier_mask(XA) & outlier_mask(XB)
        XAk, XBk = XA[keep], XB[keep]
        n = len(XAk); idx = np.random.default_rng(0).permutation(n); tr, te = idx[: int(0.8 * n)], idx[int(0.8 * n):]
        mA, mB = XAk[tr].mean(0), XBk[tr].mean(0)
        G = (XAk[tr] - mA).T @ (XAk[tr] - mA)
        W = np.linalg.solve(G + a.lam * np.trace(G) / len(G) * np.eye(len(G)), (XAk[tr] - mA).T @ (XBk[tr] - mB))
        pred = (XAk[te] - mA) @ W + mB
        r2 = 1 - np.sum((pred - XBk[te]) ** 2) / np.sum((XBk[te] - XBk[te].mean(0)) ** 2)
        HtrA = yy_states(A, [(x[0], x[1], x[2], x[3]) for x in build(tokA, FRAMES["train"])[0]], lA, emb)
        wA, _, _ = ridge_fit(HtrA, Ytr)
        dA = 10 * wA / (wA @ wA)
        dB = dA @ W
        b, m = steer_slope(B, ev, yy, lB, dB)
        rng = np.random.default_rng(1); u = rng.standard_normal(len(dB)); u *= np.linalg.norm(dB) / np.linalg.norm(u)
        br, mr = steer_slope(B, ev, yy, lB, u)
        res["donors"][name] = dict(slope=b, curve=m, ratio=b / b_own, rand_slope=br, rand_ratio=br / b_own,
                                   map_r2=float(r2), norm=float(np.linalg.norm(dB)),
                                   cos_with_own=float(dB @ dB_own / np.linalg.norm(dB) / np.linalg.norm(dB_own)),
                                   n_fit=int(n), seconds=time.time() - t0)
        print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["donors"][name].items()
                                if k != "curve"}), flush=True)
        del A
        json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
