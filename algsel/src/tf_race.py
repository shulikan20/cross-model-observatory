"""Strategy race in a small transformer: in-context induction (I) vs in-weights mapping (P).

Sequence of L tokens from vocab V. A trigger t occurs once in the context, followed by a target token;
the last position is the query t again; the model predicts the answer at the last position.
  mixed:    context target = pi(t), answer = pi(t)            (both strategies valid)
  I:        context target = r (uniform), answer = r          (pi(t) correct only at chance 1/V)
  P:        context target = r (uniform), answer = pi(t)      (copying correct only at chance 1/V)
  conflict: context target = r != pi(t); prefI = P(argmax == r) among argmax in {r, pi(t)}
pi is a fixed random permutation (seed 4242). Trigger tokens are drawn from [0, V); other context tokens avoid t.
"""
import argparse, json, math, time
import torch, torch.nn as nn, torch.nn.functional as F

def make_pi(V, K=1):
    """K random cyclic permutations (no fixed points, so pi_k(t) != t). Returns (K, V), or (V,) if K == 1."""
    gen = torch.Generator().manual_seed(4242); out = []
    for _ in range(K):
        p = torch.randperm(V, generator=gen); pi = torch.empty(V, dtype=torch.long); pi[p] = p.roll(-1); out.append(pi)
    return out[0] if K == 1 else torch.stack(out)

def sample(cond, bs, V, L, pi, g):
    """If pi is (K, V): position 0 holds a table token V + k (k uniform), and the in-weights answer is pi[k, t]."""
    K = pi.shape[0] if pi.dim() == 2 else 0
    t = torch.randint(0, V, (bs,), generator=g)
    if K:
        k = torch.randint(0, K, (bs,), generator=g); piT = pi[k, t]
    else:
        piT = pi[t]
    x = torch.randint(0, V - 1, (bs, L), generator=g)
    x = x + (x >= t[:, None]).long()                 # context tokens avoid t
    p = torch.randint(0, L - 3, (bs,), generator=g)  # trigger position (target at p+1, query at L-1)
    r = torch.randint(0, V - 1, (bs,), generator=g); r = r + (r >= t).long()   # r != t (trigger stays unique)
    if cond == "conflict":   # r != t and r != pi(t)
        lo, hi = torch.minimum(t, piT), torch.maximum(t, piT)
        r = torch.randint(0, V - 2, (bs,), generator=g); r = r + (r >= lo).long(); r = r + (r >= hi).long()
    if K: p = 1 + torch.randint(0, L - 4, (bs,), generator=g)   # keep position 0 for the table token
    tgt = piT if cond == "mixed" else r
    rows = torch.arange(bs)
    x[rows, p] = t; x[rows, p + 1] = tgt; x[:, L - 1] = t
    if K: x[:, 0] = V + k
    if cond == "Pbag":   # lookup with the in-weights answer planted at a random context position (not after the trigger)
        for i in range(bs):
            av = [j for j in range(1 if K else 0, L - 1) if j not in (int(p[i]), int(p[i]) + 1)]
            x[i, av[int(torch.randint(0, len(av), (1,), generator=g))]] = piT[i]
    ans = torch.randint(0, V, (bs,), generator=g) if cond == "R" else {"mixed": piT, "I": r, "P": piT, "Pbag": piT, "conflict": r}[cond]   # R: random-label sham
    return x, ans, r, piT

class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.l1 = nn.LayerNorm(d); s.att = nn.MultiheadAttention(d, h, batch_first=True)
        s.l2 = nn.LayerNorm(d); s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(s, x, mask):
        h = s.l1(x); x = x + s.att(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + s.mlp(s.l2(x))

class TF(nn.Module):
    def __init__(s, V, L, d, h, nl, K=0, nout=None, final_ln=True):
        super().__init__(); s.emb = nn.Embedding(V + K, d); s.pos = nn.Parameter(torch.randn(L, d) * 0.02)
        s.blocks = nn.ModuleList([Block(d, h) for _ in range(nl)]); s.ln = nn.LayerNorm(d) if final_ln else nn.Identity(); s.out = nn.Linear(d, nout or V)
        s.register_buffer("mask", torch.triu(torch.ones(L, L, dtype=torch.bool), 1))
    def forward(s, x):
        z = s.emb(x) + s.pos[: x.shape[1]]
        for b in s.blocks: z = b(z, s.mask)
        z = z[:, -1]
        if s.mean0 is not None: z = z - z.mean(0) + s.mean0   # repair "meanfix", as in parity_race.BitTF
        f = s.out(s.ln(z))
        if s.f0 is not None:                                   # repair "center": the initial function is subtracted
            with torch.no_grad(): f0 = s.f0[0](x)
            f = f - f0
        return f
    mean0 = None; f0 = None
    def repair(s, kinds, x):
        import copy
        c = copy.deepcopy(s); h = []; k = s.ln.register_forward_pre_hook(lambda mod, a: h.append(a[0].detach()))
        with torch.no_grad(): s(x)
        k.remove()
        if "meanfix" in kinds: s.mean0 = h[0].mean(0)
        if "center" in kinds: s.f0 = [c]   # in a list: not registered, so never trained

def run(cfg):
    torch.set_num_threads(1)
    V, L, K = cfg["V"], cfg["L"], cfg.get("K", 1); pi = make_pi(V, K)
    torch.manual_seed(cfg["init_seed"])
    B = cfg.get("binary", False)   # binary readout: the label is a fixed random balanced bit of the answer token
    bmap = torch.randperm(V, generator=torch.Generator().manual_seed(999)) % 2 if B else None
    lab = (lambda a: bmap[a]) if B else (lambda a: a)
    m = TF(V, L, cfg["d"], cfg["heads"], cfg["layers"], K if K > 1 else 0, 2 if B else None, cfg.get("final_ln", True))
    if cfg.get("repair"): m.repair(cfg["repair"], sample(cfg["cond"], 4000, V, L, pi, torch.Generator().manual_seed(31))[0])
    if cfg.get("freeze_out"):
        for p in m.out.parameters(): p.requires_grad_(False)
    if cfg.get("out_scale"):
        with torch.no_grad(): m.out.weight.mul_(cfg["out_scale"])
    LM = cfg.get("lr_mult", {})   # per-group learning-rate multipliers: attn (attention sublayers), out (readout), rest
    def grp(n): return "attn" if ".att." in n else "out" if n.startswith("out.") else "rest"
    def mkopt():
        G = {}
        for n, p in m.named_parameters():
            if p.requires_grad: G.setdefault(grp(n), []).append(p)
        pgs = [{"params": v, "lr": cfg["lr"] * LM.get(k, 1.0), "mult": LM.get(k, 1.0)} for k, v in G.items()]
        return torch.optim.Adam(pgs, lr=cfg["lr"]) if cfg["opt"] == "adam" else torch.optim.SGD(pgs, lr=cfg["lr"], momentum=cfg.get("mom", 0.0))
    g = torch.Generator().manual_seed(cfg["data_seed"]); gp = torch.Generator().manual_seed(12345)
    norms = {"init": m.out.weight.norm().item()}
    if cfg.get("pre"):   # pretraining phase on another condition; the optimiser (and warm-up) restart at the switch
        out0 = {k: v.clone() for k, v in m.out.state_dict().items()}; opt = mkopt()
        for step in range(cfg["pre"]["steps"]):
            x, a, _, _ = sample(cfg["pre"]["cond"], cfg["bs"], V, L, pi, g); a = lab(a)
            loss = F.cross_entropy(m(x), a); opt.zero_grad(); loss.backward()
            if cfg.get("clip"): torch.nn.utils.clip_grad_norm_(m.parameters(), cfg["clip"])
            if cfg.get("warmup"):
                for pg in opt.param_groups: pg["lr"] = cfg["lr"] * pg["mult"] * min(1.0, (step + 1) / cfg["warmup"])
            opt.step()
        norms["switch"] = m.out.weight.norm().item()
        if cfg.get("reset_after_pre") in ("out", "out_rescaled"): m.out.load_state_dict(out0)
        if cfg.get("reset_after_pre") == "out_rescaled":   # fresh (init) readout direction, but with the post-pretraining norm
            with torch.no_grad(): m.out.weight.mul_(norms["switch"] / norms["init"])
        norms["after_reset"] = m.out.weight.norm().item()
    opt = mkopt()
    probes = {k: sample(k, 1000, V, L, pi, gp) for k in ("I", "P", "mixed", "conflict")}
    if B:   # map labels to bits; the conflict probe keeps only items where the two strategies give different bits
        xc, ac, rc, pc = sample("conflict", 4000, V, L, pi, gp); keep = bmap[rc] != bmap[pc]
        probes = {k: (xp, bmap[ap], bmap[rp], bmap[pp]) for k, (xp, ap, rp, pp) in probes.items() if k != "conflict"}
        probes["conflict"] = (xc[keep][:1000], bmap[ac[keep]][:1000], bmap[rc[keep]][:1000], bmap[pc[keep]][:1000])
    if cfg.get("probe_pbag") or cfg["cond"] == "Pbag":
        xb, ab, rb, pb = sample("Pbag", 1000, V, L, pi, gp); probes["Pbag"] = (xb, lab(ab), lab(rb), lab(pb))
    log = []; t0 = time.time(); nclip = 0; gsum = 0.0; nst = 0
    for step in range(cfg["steps"] + 1):
        if step % cfg["eval_every"] == 0:
            with torch.no_grad():
                r = {"step": step}
                for k, (xp, ap, rp, pp) in probes.items():
                    lo = m(xp); pr = lo.argmax(-1)
                    if k == "conflict":
                        hitI = (pr == rp).float(); hitP = (pr == pp).float()
                        r["prefI"] = (hitI.sum() / (hitI.sum() + hitP.sum()).clamp(min=1)).item()
                        r["conf_I"] = hitI.mean().item(); r["conf_P"] = hitP.mean().item()
                    else:
                        r["acc" + k] = (pr == ap).float().mean().item()
                        r["c" + k] = (1 - F.softmax(lo, -1).gather(1, ap[:, None]).squeeze(1)).mean().item()
                r["a_norm"] = m.out.weight.norm().item()
                log.append(r)
            if cfg.get("stop") and step > 0:
                k = cfg["stop"]; key = cfg.get("stop_key", {"I": "accI", "P": "accP", "mixed": "accmixed", "Pbag": "accPbag"}[cfg["cond"]])
                if len(log) > k and all(l.get(key, 0) >= 0.95 for l in log[-k:]): break
        x, a, _, _ = sample(cfg["cond"], cfg["bs"], V, L, pi, g); a = lab(a)
        loss = F.cross_entropy(m(x), a)
        opt.zero_grad(); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), cfg["clip"] if cfg.get("clip") else float("inf"))
        nclip += int(bool(cfg.get("clip")) and gn.item() > cfg["clip"]); gsum += gn.item(); nst += 1
        if cfg.get("warmup"):
            for pg in opt.param_groups: pg["lr"] = cfg["lr"] * pg["mult"] * min(1.0, (step + 1) / cfg["warmup"])
        if cfg.get("gdiag") and step % cfg["eval_every"] == 0:   # per-group gradient norms (before the optimiser step)
            gd = {}
            for n, p in m.named_parameters():
                if p.grad is not None: gd[grp(n)] = gd.get(grp(n), 0.0) + p.grad.norm().item() ** 2
            log[-1]["gn"] = {k: v ** 0.5 for k, v in gd.items()}
        opt.step()
    return {"cfg": cfg, "log": log, "secs": time.time() - t0, "norms": norms, "clip_frac": nclip / max(nst, 1), "mean_gnorm": gsum / max(nst, 1)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cfg", required=True); ap.add_argument("--out")
    a = ap.parse_args(); r = run(json.loads(a.cfg))
    if a.out: json.dump(r, open(a.out, "w"))
    else:
        for l in r["log"][:: max(1, len(r["log"]) // 15)]: print({k: round(v, 3) for k, v in l.items()})
        print("secs", round(r["secs"], 1))
