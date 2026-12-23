"""Moving-window-sum task of Gopalani & Hu 2025 (arXiv 2506.13688), written from the paper's description (not their code):
x_1..x_16 in 1..16, SEP=17, y_1=x_1, y_i=(x_{i-1}+x_i) mod 17; one layer, one head, causal linear attention, pre-LayerNorm,
d=256, next-token loss over the whole sequence, 256 fresh sequences per step.
fix=True: the mean of the final state over batch and positions is held at its initial value (one vector).
scale=True: the final normalisation divides by a constant (its mean divisor at initialisation) instead of the current length."""
import time, torch, torch.nn as nn
F = nn.functional
def sample(bs, g, n=16, p=17):
    x = torch.randint(1, p, (bs, n), generator=g); y = torch.cat([x[:, :1], (x[:, 1:] + x[:, :-1]) % p], 1)
    return torch.cat([x, torch.full((bs, 1), p), y], 1)
class Net(nn.Module):
    def __init__(s, V=18, L=32, d=256):
        super().__init__(); s.emb = nn.Embedding(V, d); s.pos = nn.Embedding(L, d)
        s.l1, s.l2, s.l3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        s.k, s.q, s.v, s.o = (nn.Linear(d, d) for _ in range(4)); s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)); s.out = nn.Linear(d, V)
        for m in s.modules():                                    # GPT-2 style initialisation
            if isinstance(m, (nn.Linear, nn.Embedding)): nn.init.normal_(m.weight, 0, .02)
            if isinstance(m, nn.Linear): nn.init.zeros_(m.bias)
        s.mean0 = None; s.sd0 = None
    def state(s, t):
        h = s.emb(t) + s.pos.weight[: t.shape[1]]; a = s.l1(h)
        h = h + s.o(torch.tril(s.q(a) @ s.k(a).transpose(1, 2)) @ s.v(a)); h = h + s.mlp(s.l2(h))
        return h
    def forward(s, t):
        h = s.state(t)
        if s.mean0 is not None: h = h - h.mean((0, 1)) + s.mean0
        s.h = h.detach()
        if s.sd0 is not None: return s.out((h - h.mean(-1, keepdim=True)) / s.sd0 * s.l3.weight + s.l3.bias)
        return s.out(s.l3(h))
def run(cfg):
    torch.set_num_threads(1); torch.manual_seed(cfg["init_seed"]); m = Net(d=cfg.get("d", 256)); n = 16
    g = torch.Generator().manual_seed(cfg["data_seed"]); P = sample(256, torch.Generator().manual_seed(12345))
    if cfg.get("fix"):
        with torch.no_grad(): m.mean0 = m.state(P[:, :-1]).mean((0, 1))
    if cfg.get("scale"):
        with torch.no_grad(): m.sd0 = m.state(P[:, :-1]).var(-1, unbiased=False).add(1e-5).sqrt().mean()
    opt = torch.optim.Adam(m.parameters(), lr=cfg["lr"]) if cfg["opt"] == "adam" else torch.optim.SGD(m.parameters(), lr=cfg["lr"], momentum=cfg.get("mom", 0.))
    log = []; t0 = time.time(); hit = 0
    for step in range(cfg["steps"] + 1):
        if step % cfg["eval_every"] == 0:
            with torch.no_grad():
                f = m(P[:, :-1])[:, n:]; y = P[:, n + 1:]; h = m.h[:, n + 1:]; u = F.normalize(h, dim=-1); c = u @ u.transpose(1, 2); k = c.shape[1]
                mu = m.h.mean((0, 1))
                log.append(dict(step=step, acc=(f.argmax(-1) == y)[:, 1:].float().mean().item(), acc1=(f.argmax(-1) == y)[:, 0].float().mean().item(),
                    loss=F.cross_entropy(f.reshape(-1, 18), y.reshape(-1)).item(), cos=((c.sum((1, 2)) - k) / (k * (k - 1))).mean().item(),
                    common=mu.norm().item(), spread=(m.h - mu).norm(dim=-1).mean().item()))
            hit = hit + 1 if log[-1]["acc"] >= .95 else 0
            if hit >= 3: break
        t = sample(cfg["bs"], g); loss = F.cross_entropy(m(t[:, :-1]).reshape(-1, 18), t[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward()
        if cfg.get("clip"): nn.utils.clip_grad_norm_(m.parameters(), cfg["clip"])
        opt.step()
    return {"cfg": cfg, "log": log, "secs": time.time() - t0}
