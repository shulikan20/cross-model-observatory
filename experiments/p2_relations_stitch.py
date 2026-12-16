"""G4: does an LM *use* relation information mapped from an image-only vision encoder? (D-030)

Functional/causal follow-up to G3b (H-033, geometric/decodable level). For an unseen object pair (x, y):

  neutral prompt   "The {x} is near the {y}. To be precise, the {x} is"  + candidate " {PHRASE[r]} the {y}"
  injection        at layer l, the state of the last token of "{y}" in the neutral sentence is REPLACED by
                   base_p + alpha * M(v_c(p, r))
                   base_p = the LM's own mean state over the pair's kept relations (true sentences, template 0);
                   v_c    = the vision vector of scene (p, r), averaged over 4 jitters, centred on the pair's kept
                            relations; M = ridge map vision -> LM relation vectors, fit on FIT pairs, with the
                            two test relations (r1, r2) left out (leave-two-relations-out, as in G3b's 2v2).
  score            d(v) = logp(cand r1 | v) - logp(cand r2 | v). A fold is correct if d(v_r1) > d(v_r2)
                   (ties 0.5). Chance 0.5; the LM's prior over candidates cancels in the contrast.

Sources: dinov2s|mean, vit-sup|mean, clip-vis|mean (saw text; reported separately), vit-rand|mean and pixels-rgb
(floors), randdir (base + random direction with the dinov2 vector's norm). References: 'oracle' injects the LM's own
state of the true sentence; 'text' is the true sentence unpatched (relation word visible).

Stage 1 (fit pairs, 40 sampled): oracle 2v2 at fracs 0.25 / 0.5 / 0.75 -> the layer with the best oracle
cross-type accuracy is used (rule fixed in FINDINGS before running). If that oracle is < 0.70, stop: the readout
cannot see relation information at that position (insufficient measurement sensitivity).
Stage 2 (--split explore|confirm): all sources, alpha 1 / 3, at the chosen layer.

    python3 -m experiments.p2_relations_stitch --split explore      # Mac (vision cache lives there)
"""
from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import os

import numpy as np
import torch

from lab import models
from lab.data.relations import PAIR_RELS, PHRASE, stimuli
from lab.runs import Logger, dump

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VCACHE = os.path.join(ROOT, "cache", "relations_v2")
RUN = os.path.join(ROOT, "runs", "p2-relations-stitch")
LMS = ["qwen1.5b", "smollm1.7b", "olmo1b", "qwen3b"]
SOURCES = ["dinov2s|mean", "vit-sup|mean", "clip-vis|mean", "vit-rand|mean", "pixels-rgb", "randdir"]
ALPHAS = [1.0, 3.0]
FRACS = [0.25, 0.5, 0.75]
ANT = {(0, 1), (2, 3), (4, 5), (6, 7)}
CONTACT = {(0, 4), (1, 5)}  # above vs on, below vs under
NR = len(PAIR_RELS)
EXTRA_VISION = []  # 2026-12-16 (D-047): extra random-init ViT seeds, set by --rand-seeds


def ridge(X, Y, lam=1.0):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    G = Xc.T @ Xc
    W = np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), Xc.T @ Yc)
    return lambda Z: (Z - mx) @ W + my


def true_sent(x, y, r):
    return f"The {x} is {PHRASE[r]} the {y}"


def neutral(x, y):
    return f"The {x} is near the {y}"


def suffix(x):
    return f". To be precise, the {x} is"


def cand(y, r):
    return f" {PHRASE[r]} the {y}"


def last_tok_index(tok, text):
    return len(models.encode(tok, text)) - 1


@torch.no_grad()
def sent_states(model, tok, sents, layers, bs=64):
    """hidden_states[l] at the last token of each sentence -> {l: [n, d]}."""
    dev = next(model.parameters()).device
    out = {l: [] for l in layers}
    for i in range(0, len(sents), bs):
        enc = [models.encode(tok, s) for s in sents[i:i + bs]]
        T = max(map(len, enc)); pad = tok.pad_token_id
        ids = torch.tensor([[pad] * (T - len(e)) + e for e in enc], device=dev)
        mask = torch.tensor([[0] * (T - len(e)) + [1] * len(e) for e in enc], device=dev)
        hs = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
        for l in layers:
            out[l].append(hs[l][:, -1].float().cpu().numpy())
    return {l: np.concatenate(v).astype(np.float64) for l, v in out.items()}


@contextlib.contextmanager
def replace_rows(model, layer, pos, V):
    """Replace hidden_states[layer][b, pos[b]] with V[b] (one position per row; rows are left-padded)."""
    mod = models.hook_module(model, layer)
    Vt = torch.tensor(np.asarray(V), dtype=torch.float32)
    P = torch.tensor(np.asarray(pos), dtype=torch.long)

    def hook(module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        hs = hs.clone()
        hs[torch.arange(hs.shape[0], device=hs.device), P.to(hs.device)] = Vt.to(hs.dtype).to(hs.device)
        return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs
    h = mod.register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


@torch.no_grad()
def score(model, tok, prefix, cands, layer=None, pos=None, V=None, bs=64, rows=None):
    """Sum logp of each candidate continuation after prefix; rows = (vector, candidate) pairs, default the full
    product. V: [nV, d] vectors injected at (layer, pos of the unpadded prefix) or None (no patch).
    Left padding + logits_to_keep: only the candidate span's logits are materialised (2026-12-13 fix: the first
    version kept full-vocabulary log-probs for every position and grew to 17 GB on MPS)."""
    dev = next(model.parameters()).device
    p_ids = models.encode(tok, prefix)
    c_ids = [models.encode(tok, prefix + c)[len(p_ids):] for c in cands]
    for c in cands:
        assert models.encode(tok, prefix + c)[:len(p_ids)] == p_ids, (prefix, c)
    nV = 1 if V is None else len(V)
    rows = rows if rows is not None else [(v, k) for v in range(nV) for k in range(len(cands))]
    out = np.full((nV, len(cands)), np.nan)
    pad = tok.pad_token_id
    for i in range(0, len(rows), bs):
        chunk = rows[i:i + bs]
        seqs = [p_ids + c_ids[k] for _, k in chunk]
        T = max(map(len, seqs)); pads = [T - len(q) for q in seqs]
        ids = torch.tensor([[pad] * pd + q for pd, q in zip(pads, seqs)], device=dev)
        mask = torch.tensor([[0] * pd + [1] * len(q) for pd, q in zip(pads, seqs)], device=dev)
        keep = max(len(c_ids[k]) for _, k in chunk) + 1
        ctx = (replace_rows(model, layer, [pd + pos for pd in pads], V[[v for v, _ in chunk]])
               if V is not None else contextlib.nullcontext())
        with ctx:
            posid = (mask.cumsum(1) - 1).clamp(min=0)  # positions as if unpadded
            logits = model(input_ids=ids, attention_mask=mask, position_ids=posid, logits_to_keep=keep).logits
        lp = torch.log_softmax(logits.float(), -1).cpu()
        del logits
        for b, (v, k) in enumerate(chunk):
            tgt = c_ids[k]; n = len(tgt)
            out[v, k] = float(sum(lp[b, keep - n - 1 + j, t] for j, t in enumerate(tgt)))
        del lp
    return out


def free_cache():
    import gc
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def two_v_two(D):
    """D[r_inj, r_cand] -> per relation pair accuracy of d(v_r1) > d(v_r2), d = D[:, r1] - D[:, r2]."""
    out = {}
    for r1, r2 in itertools.combinations(range(NR), 2):
        a = D[r1, r1] - D[r1, r2]; b = D[r2, r1] - D[r2, r2]
        out[(r1, r2)] = 1.0 if a > b else (0.5 if a == b else 0.0)
    return out


def summarise(acc):
    """acc: list of dicts (r1, r2) -> correct; -> all / cross / antonym / contact means."""
    keys = list(acc[0])
    m = lambda ks: float(np.mean([a[k] for a in acc for k in ks]))
    cross = [k for k in keys if k not in ANT]
    return dict(all=m(keys), cross=m(cross), antonym=m([k for k in keys if k in ANT]), contact=m([k for k in keys if k in CONTACT]))


def vision_table(S):
    """source -> {pair: [8, d]} averaged over jitters (G3b v2 scenes, 4 jitters)."""
    F = {}
    for v in ["dinov2s", "vit-sup", "clip-vis", "vit-rand"] + EXTRA_VISION:
        F[f"{v}|mean"] = np.load(os.path.join(VCACHE, f"{v}.npz"))["mean"].astype(np.float64)
    F["pixels-rgb"] = np.load(os.path.join(VCACHE, "pixels_rgb.npz"))["x"].astype(np.float64)
    out = {}
    for src, X in F.items():
        T = {}
        for k, s in enumerate(S):
            if s["y"] == "jar":
                continue
            T.setdefault(s["pair"], {}).setdefault(s["rel"], []).append(X[k])
        out[src] = {p: np.stack([np.mean(d[r], 0) for r in PAIR_RELS]) for p, d in T.items()}
    return out


def main():
    global RUN, ALPHAS, FRACS, SOURCES, EXTRA_VISION
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="explore", choices=["explore", "confirm"])
    ap.add_argument("--models", default=",".join(LMS))
    ap.add_argument("--n-fit-oracle", type=int, default=40)
    ap.add_argument("--smoke", action="store_true", help="2 test pairs, 4 oracle pairs, fake vision if no cache")
    ap.add_argument("--rand-seeds", default="", help="2026-12-16 (D-047 audit): add vit-rand<k>|mean sources")
    ap.add_argument("--sources", default="", help="comma-separated subset of sources (default: all)")
    ap.add_argument("--fracs", default="", help="depth fractions for the oracle layer choice (default 0.25,0.5,0.75)")
    ap.add_argument("--run", default="", help="run folder name under runs/ (default p2-relations-stitch)")
    a = ap.parse_args()
    if a.rand_seeds:
        EXTRA_VISION = [f"vit-rand{k}" for k in a.rand_seeds.split(",")]
        SOURCES = SOURCES[:-1] + [f"{v}|mean" for v in EXTRA_VISION] + SOURCES[-1:]
    if a.sources:
        keep = a.sources.split(","); assert all(k in SOURCES for k in keep), keep
        SOURCES = [s_ for s_ in SOURCES if s_ in keep]
    if a.fracs:
        FRACS = [float(f) for f in a.fracs.split(",")]
    if a.run:
        RUN = os.path.join(ROOT, "runs", a.run)
    os.makedirs(RUN, exist_ok=True)
    S = stimuli(n_jitter=4)
    pairs = {sp: sorted({s["pair"] for s in S if s["split"] == sp and s["y"] != "jar"}) for sp in ("fit", a.split)}
    xy = {s["pair"]: (s["x"], s["y"]) for s in S}
    if a.smoke:
        RUN = os.path.join(ROOT, "runs", "p2-relations-stitch-smoke"); os.makedirs(RUN, exist_ok=True)
        a.n_fit_oracle = 2; pairs[a.split] = pairs[a.split][:1]; ALPHAS = [1.0]; FRACS = [0.5]
    if os.path.exists(VCACHE):
        VT = vision_table(S)
    else:
        assert a.smoke, "vision cache missing (cache/relations_v2 lives on the Mac)"
        r = np.random.default_rng(0)
        VT = {s_: {p: r.standard_normal((NR, 32)) for p in xy} for s_ in SOURCES if s_ != "randdir"}
    log = Logger(os.path.join(RUN, "log.txt"))
    rng0 = np.random.default_rng(0)
    oracle_pairs = sorted(rng0.choice(pairs["fit"], a.n_fit_oracle, replace=False).tolist())
    for name in a.models.split(","):
        outp = os.path.join(RUN, f"{a.split}_{name}.json")
        if os.path.exists(outp):
            log(f"[g4] {name} exists, skip"); continue
        model, tok = models.load(name); model.eval()
        L = model.config.num_hidden_layers
        lay = {f: int(round(f * L)) for f in FRACS}
        allp = pairs["fit"] + pairs[a.split]
        sents = [true_sent(*xy[p], r) for p in allp for r in PAIR_RELS]
        H = sent_states(model, tok, sents, sorted(set(lay.values())))
        H = {l: h.reshape(len(allp), NR, -1) for l, h in H.items()}
        Hp = {l: dict(zip(allp, h)) for l, h in H.items()}
        res = dict(model=name, n_layers=L, layers=lay)
        # ---- stage 1: oracle on fit pairs, choose the layer
        orc = {}
        for f, l in lay.items():
            acc = []
            for p in oracle_pairs:
                x, y = xy[p]; pre = neutral(x, y) + suffix(x); pos = last_tok_index(tok, neutral(x, y))
                D = score(model, tok, pre, [cand(y, r) for r in PAIR_RELS], l, pos, Hp[l][p])
                acc.append(two_v_two(D))
            orc[f] = summarise(acc)
            log(f"[g4] {name} oracle fit f={f} (layer {l}): {orc[f]}")
        res["oracle_fit"] = orc
        fbest = max(FRACS, key=lambda f: orc[f]["cross"])
        res["chosen_frac"] = fbest
        if orc[fbest]["cross"] < 0.70:
            res["stopped"] = "oracle below 0.70 at every layer: readout insufficient"
            log(f"[g4] {name}: {res['stopped']}"); dump(res, outp); del model; continue
        l = lay[fbest]
        # ---- maps per fold (fit pairs, kept relations, kept-relation centring)
        folds = list(itertools.combinations(range(NR), 2))
        maps = {}
        Yfit = np.stack([Hp[l][p] for p in pairs["fit"]])
        for src in [s_ for s_ in SOURCES if s_ != "randdir"]:
            Xfit = np.stack([VT[src][p] for p in pairs["fit"]])
            for (r1, r2) in folds:
                keep = [q for q in range(NR) if q not in (r1, r2)]
                Xc = Xfit - Xfit[:, keep].mean(1, keepdims=True); Yc = Yfit - Yfit[:, keep].mean(1, keepdims=True)
                maps[(src, r1, r2)] = ridge(Xc[:, keep].reshape(-1, Xc.shape[-1]), Yc[:, keep].reshape(-1, Yc.shape[-1]))
        # ---- stage 2: test pairs
        rng = np.random.default_rng(1)
        acc = {(s, al): [] for s in SOURCES for al in ALPHAS}
        delta = {(s, al): [] for s in SOURCES for al in ALPHAS}
        dmg = {(s, al): [] for s in SOURCES for al in ALPHAS}
        acc_or, acc_txt = [], []
        for p in pairs[a.split]:
            x, y = xy[p]; pre = neutral(x, y) + suffix(x); pos = last_tok_index(tok, neutral(x, y))
            cands = [cand(y, r) for r in PAIR_RELS]
            base_lp = score(model, tok, pre, cands)[0]
            acc_or.append(two_v_two(score(model, tok, pre, cands, l, pos, Hp[l][p])))
            Dt = np.stack([score(model, tok, true_sent(x, y, r) + suffix(x), cands)[0] for r in PAIR_RELS])
            acc_txt.append(two_v_two(Dt))
            Hy = Hp[l][p]
            for src in SOURCES:
                for al in ALPHAS:
                    V, idx = [], []
                    for (r1, r2) in folds:
                        keep = [q for q in range(NR) if q not in (r1, r2)]
                        base = Hy[keep].mean(0)
                        if src == "randdir":
                            Xv = VT["dinov2s|mean"][p]; Xv = Xv - Xv[keep].mean(0)
                            ref = maps[("dinov2s|mean", r1, r2)](Xv[[r1, r2]])
                            for k in range(2):
                                u = rng.standard_normal(base.shape); u /= np.linalg.norm(u)
                                V.append(base + al * np.linalg.norm(ref[k]) * u)
                        else:
                            Xv = VT[src][p]; Xv = Xv - Xv[keep].mean(0)
                            mv = maps[(src, r1, r2)](Xv[[r1, r2]])
                            V += [base + al * mv[0], base + al * mv[1]]
                        idx.append((r1, r2))
                    rows = [(2 * j + i, r) for j, (r1, r2) in enumerate(idx) for i in range(2) for r in (r1, r2)]
                    sc = score(model, tok, pre, cands, l, pos, np.stack(V), rows=rows)
                    fold_acc = {}
                    for j, (r1, r2) in enumerate(idx):
                        d1 = sc[2 * j, r1] - sc[2 * j, r2]; d2 = sc[2 * j + 1, r1] - sc[2 * j + 1, r2]
                        fold_acc[(r1, r2)] = 1.0 if d1 > d2 else (0.5 if d1 == d2 else 0.0)
                        delta[(src, al)].append(d1 - d2)
                        dmg[(src, al)].append(float(np.mean(base_lp[[r1, r2]]) - np.mean(sc[2 * j:2 * j + 2][:, [r1, r2]])))
                    acc[(src, al)].append(fold_acc)
            free_cache()
            log(f"[g4] {name} pair {p} done")
        res["chosen_layer"] = l
        res["oracle_test"] = summarise(acc_or); res["text_test"] = summarise(acc_txt)
        res["cells"] = {f"{s}|{al}": dict(**summarise(acc[(s, al)]), delta=float(np.mean(delta[(s, al)])),
                                          damage=float(np.median(dmg[(s, al)]))) for s in SOURCES for al in ALPHAS}
        dump(res, outp)
        log(f"[g4] {name} done: oracle {res['oracle_test']['cross']:.2f} text {res['text_test']['cross']:.2f} "
            + " ".join(f"{s}@1 {res['cells'][f'{s}|1.0']['cross']:.2f}" for s in SOURCES))
        del model
    log("[g4] done")


if __name__ == "__main__":
    main()
