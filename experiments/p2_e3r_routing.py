"""E3R (D-058 "E3"): same greater-than behaviour, different internal routing across PolyPythia seeds: what kind of difference?

Within each model only (no cross-model maps). Prompts and frames as experiments/p2_e3_format.py (greater-than, YY token).
For pairs (base, src) of eval prompts with the same frame and |Y_b - Y_s| >= 20 (positions align: the prompts differ only
at the YY token), the residual stream at hidden_states[l] is replaced by src's at a position group G:
    G in {yy, post (yy+1 .. last-1), last, after (= post + last)}
Dependence D(G, l) = [s(patched) - s(base)] / [s(src) - s(base)], s(p, Y) = P(>Y) - P(<Y) at the last position,
pairs with |denominator| >= 0.2 (as M5). Layers: every l in 0..L-1 (l = L is after the final norm; not patched).
Also per model:
  redundancy R(l) = D(yy, l) + D(after, l) - 1   (0: information partitioned; > 0: redundant copies; < 0: both needed)
  behaviour profile: s-score residual curve r(Y) = s(p_Y, Y) - ideal(Y) per eval frame, and on OOD frames
  (new centuries/wordings), averaged per Y.
Outputs one json per model; the comparison across seeds is in p2_e3r_score.py.

    python3 -m experiments.p2_e3r_routing --models pythia160m-s5,... --split val --out runs/p2-e3r-val
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.p2_e3_format import FRAMES, build, s_score
from lab import models

OOD = {"val": [("In the year {C}{Y} the old treaty was signed, and it was renewed in {C}", "14")],
       "test": [("The ship sailed first in {C}{Y} and returned in {C}", "13"),
                ("Records from {C}{Y} were updated again in {C}", "16")]}
GROUPS = ("yy", "post", "last", "after")


def batch(items):
    T = max(len(x[0]) for x in items)
    ids = torch.zeros((len(items), T), dtype=torch.long); mask = torch.zeros_like(ids)
    for k, (x, *_r) in enumerate(items):
        ids[k, :len(x)] = torch.tensor(x); mask[k, :len(x)] = 1
    return ids, mask


@torch.no_grad()
def forward(model, items, yy_ids, hook_layer=None, deltas=None):
    """probs over YY tokens at each item's last position; optionally add deltas [n, T, d] at hidden_states[hook_layer]."""
    blocks = models.blocks(model); dev = next(model.parameters()).device
    ids, mask = batch(items)
    hdl = None
    if hook_layer is not None:
        D = deltas.to(dev)
        if hook_layer == 0:
            def pre(mod, args, kwargs):
                if args:
                    x = args[0] + D.to(args[0].dtype); return (x,) + tuple(args[1:]), kwargs
                kwargs["hidden_states"] = kwargs["hidden_states"] + D.to(kwargs["hidden_states"].dtype); return args, kwargs
            hdl = blocks[0].register_forward_pre_hook(pre, with_kwargs=True)
        else:
            def fh(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h += D.to(h.dtype)
                return out
            hdl = blocks[hook_layer - 1].register_forward_hook(fh)
    try:
        o = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), output_hidden_states=hook_layer is None)
    finally:
        if hdl is not None:
            hdl.remove()
    P = []
    for k, (x, *_r) in enumerate(items):
        pr = o.logits[k, len(x) - 1].float().softmax(-1).cpu()[yy_ids].numpy(); P.append(pr / pr.sum())
    H = None if hook_layer is not None else [h.float().cpu() for h in o.hidden_states]
    return np.stack(P), H


def group_pos(item, g):
    ids, p = item[0], item[1]; last = len(ids) - 1
    return {"yy": [p], "post": list(range(p + 1, last)), "last": [last], "after": list(range(p + 1, last + 1))}[g]


def routing(model, ev, yy_ids, L, n_pairs, rng, bs=16):
    by_frame = {}
    for i, it in enumerate(ev):
        by_frame.setdefault(it[3], []).append(i)
    pairs = []
    while len(pairs) < n_pairs * 3:
        f = rng.choice(list(by_frame)); a, b = rng.choice(by_frame[f], 2, replace=False)
        if abs(ev[a][2] - ev[b][2]) >= 20:
            pairs.append((a, b))
    # keep pairs with a usable denominator
    Pall, Hall = {}, {}
    need = sorted({i for ab in pairs for i in ab})
    for s in range(0, len(need), bs):
        ch = need[s:s + bs]
        P, H = forward(model, [ev[i] for i in ch], yy_ids)
        for k, i in enumerate(ch):
            Pall[i] = P[k]; Hall[i] = [h[k, :len(ev[i][0])] for h in H]
    good = [(a, b) for a, b in pairs if abs(s_score(Pall[b], ev[b][2]) - s_score(Pall[a], ev[b][2])) >= 0.2][:n_pairs]
    D = {g: np.full(L, np.nan) for g in GROUPS}; Dp = {g: [None] * L for g in GROUPS}
    for l in range(L):
        for g in GROUPS:
            sc = []
            for s in range(0, len(good), bs):
                ch = good[s:s + bs]
                T = max(len(ev[a][0]) for a, _ in ch)
                d = Hall[ch[0][0]][0].shape[-1]
                delta = torch.zeros(len(ch), T, d)
                for k, (a, b) in enumerate(ch):
                    for pos in group_pos(ev[a], g):
                        delta[k, pos] = Hall[b][l][pos] - Hall[a][l][pos]
                Pp, _ = forward(model, [ev[a] for a, _ in ch], yy_ids, l, delta)
                for k, (a, b) in enumerate(ch):
                    Y = ev[b][2]; base, src = s_score(Pall[a], Y), s_score(Pall[b], Y)
                    sc.append((s_score(Pp[k], Y) - base) / (src - base))
            D[g][l] = float(np.mean(sc)); Dp[g][l] = [float(x) for x in sc]
    return D, Dp, len(good)


def profile(model, items, yy_ids, bs=32):
    P = np.concatenate([forward(model, items[s:s + bs], yy_ids)[0] for s in range(0, len(items), bs)])
    r = {}
    for k, it in enumerate(items):
        Y = it[2]; r.setdefault(int(it[3]), {})[Y] = float(s_score(P[k], Y) - ((99 - Y) - Y) / 100)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True); ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--out", required=True); ap.add_argument("--n-pairs", type=int, default=48)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name in a.models.split(","):
        path = os.path.join(a.out, name.replace("@", "_") + f".{a.split}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(name); model.eval()
        L = models.n_layers(model)
        ev, yy_ids = build(tok, FRAMES[a.split]); ood, _ = build(tok, OOD[a.split])
        D, Dp, n = routing(model, ev, yy_ids, L, a.n_pairs, np.random.default_rng(0))
        res = dict(model=name, split=a.split, L=L, n_pairs=n, D={g: v.tolist() for g, v in D.items()},
                   R=(D["yy"] + D["after"] - 1).tolist(), D_pairs=Dp, profile_eval=profile(model, ev, yy_ids),
                   profile_ood=profile(model, ood, yy_ids), n_eval=len(ev), n_ood=len(ood))
        json.dump(res, open(path, "w"), indent=1)
        print(f"[e3r] {name}: L={L} pairs={n} D_yy(mid)={D['yy'][L // 2]:.2f} D_after(mid)={D['after'][L // 2]:.2f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        del model


if __name__ == "__main__":
    main()
