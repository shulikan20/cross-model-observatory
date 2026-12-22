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

def make_pi(V):
    """Random cyclic permutation (no fixed points, so pi(t) != t)."""
    p = torch.randperm(V, generator=torch.Generator().manual_seed(4242)); pi = torch.empty(V, dtype=torch.long)
    pi[p] = p.roll(-1); return pi

def sample(cond, bs, V, L, pi, g):
    t = torch.randint(0, V, (bs,), generator=g)
    x = torch.randint(0, V - 1, (bs, L), generator=g)
    x = x + (x >= t[:, None]).long()                 # context tokens avoid t
    p = torch.randint(0, L - 3, (bs,), generator=g)  # trigger position (target at p+1, query at L-1)
    r = torch.randint(0, V - 1, (bs,), generator=g); r = r + (r >= t).long()   # r != t (trigger stays unique)
    if cond == "conflict":   # r != t and r != pi(t)
        lo, hi = torch.minimum(t, pi[t]), torch.maximum(t, pi[t])
        r = torch.randint(0, V - 2, (bs,), generator=g); r = r + (r >= lo).long(); r = r + (r >= hi).long()
    tgt = pi[t] if cond == "mixed" else r
    rows = torch.arange(bs)
    x[rows, p] = t; x[rows, p + 1] = tgt; x[:, L - 1] = t
    ans = {"mixed": pi[t], "I": r, "P": pi[t], "conflict": r}[cond]
    return x, ans, r, pi[t]

class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.l1 = nn.LayerNorm(d); s.att = nn.MultiheadAttention(d, h, batch_first=True)
        s.l2 = nn.LayerNorm(d); s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(s, x, mask):
        h = s.l1(x); x = x + s.att(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + s.mlp(s.l2(x))

class TF(nn.Module):
    def __init__(s, V, L, d, h, nl):
        super().__init__(); s.emb = nn.Embedding(V, d); s.pos = nn.Parameter(torch.randn(L, d) * 0.02)
        s.blocks = nn.ModuleList([Block(d, h) for _ in range(nl)]); s.ln = nn.LayerNorm(d); s.out = nn.Linear(d, V)
        s.register_buffer("mask", torch.triu(torch.ones(L, L, dtype=torch.bool), 1))
    def forward(s, x):
        z = s.emb(x) + s.pos[: x.shape[1]]
        for b in s.blocks: z = b(z, s.mask)
        return s.out(s.ln(z[:, -1]))

def run(cfg):
    torch.set_num_threads(1)
    V, L = cfg["V"], cfg["L"]; pi = make_pi(V)
    torch.manual_seed(cfg["init_seed"])
    m = TF(V, L, cfg["d"], cfg["heads"], cfg["layers"])
    if cfg.get("out_scale"):
        with torch.no_grad(): m.out.weight.mul_(cfg["out_scale"])
    opt = torch.optim.Adam(m.parameters(), lr=cfg["lr"]) if cfg["opt"] == "adam" else \
        torch.optim.SGD(m.parameters(), lr=cfg["lr"], momentum=cfg.get("mom", 0.0))
    g = torch.Generator().manual_seed(cfg["data_seed"]); gp = torch.Generator().manual_seed(12345)
    probes = {k: sample(k, 1000, V, L, pi, gp) for k in ("I", "P", "mixed", "conflict")}
    log = []; t0 = time.time()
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
                k = cfg["stop"]; key = cfg.get("stop_key", "accM")
                if len(log) > k and all(l.get(key, 0) >= 0.95 for l in log[-k:]): break
        x, a, _, _ = sample(cfg["cond"], cfg["bs"], V, L, pi, g)
        loss = F.cross_entropy(m(x), a)
        opt.zero_grad(); loss.backward(); opt.step()
    return {"cfg": cfg, "log": log, "secs": time.time() - t0}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cfg", required=True); ap.add_argument("--out")
    a = ap.parse_args(); r = run(json.loads(a.cfg))
    if a.out: json.dump(r, open(a.out, "w"))
    else:
        for l in r["log"][:: max(1, len(r["log"]) // 15)]: print({k: round(v, 3) for k, v in l.items()})
        print("secs", round(r["secs"], 1))
