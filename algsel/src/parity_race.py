"""Two redundant sparse-parity strategies; train an MLP under three data conditions
with identical initialisation and data-sampling seeds:
  mixed : y = par(S_A) = par(S_B)       (both strategies valid)
  A     : y = par(S_A), S_B bits independent of y
  B     : y = par(S_B), S_A bits independent of y
Probes (fresh samples, fixed seed): accA (A-only data), accB (B-only data),
conflict preference prefA = fraction following par(S_A) when par(S_A) != par(S_B).
"""
import argparse, json, time, numpy as np, torch, torch.nn as nn

def sample(n, SA, SB, cond, bs, g, lin=None):
    if lin is not None: return sample_lin(n, SA, cond, bs, g, **lin)
    return sample_par(n, SA, SB, cond, bs, g)

def sample_lin(n, SA, cond, bs, g, d=10, alpha=1.0, useed=777):
    """Strategy A = parity of S_A bits (abrupt); strategy B = sign(u.z) on a Gaussian block z (gradual).
    Input = [bits (n), alpha * z (d)]. Mixed/conflict: reflect z through the hyperplane u.z=0 where needed."""
    x = torch.randint(0, 2, (bs, n), generator=g).float() * 2 - 1
    z = torch.randn(bs, d, generator=g)
    u = torch.randn(d, generator=torch.Generator().manual_seed(useed)); u = u / u.norm()
    pa = x[:, SA].prod(1); pb = torch.sign(z @ u)
    if cond in ("mixed", "conflict"):
        bad = (pa != pb) if cond == "mixed" else (pa == pb)
        z[bad] = z[bad] - 2 * (z[bad] @ u)[:, None] * u[None]
        pb = torch.sign(z @ u); y = pa
    elif cond == "A": y = pa
    elif cond == "B": y = pb
    else: raise ValueError(cond)
    return torch.cat([x, alpha * z], 1), y

def sample_par(n, SA, SB, cond, bs, g):
    """All conditions consume the generator identically, so that runs with the same
    data_seed see the same base bits (only the S_A / S_B bits touched below differ)."""
    x = torch.randint(0, 2, (bs, n), generator=g).float() * 2 - 1
    side = torch.randint(0, 2, (bs,), generator=g)            # which set to edit (0: S_A, 1: S_B)
    ja = torch.randint(0, len(SA), (bs,), generator=g)
    jb = torch.randint(0, len(SB), (bs,), generator=g)
    tA, tB = torch.tensor(SA), torch.tensor(SB)
    pa = x[:, SA].prod(1); pb = x[:, SB].prod(1)
    if cond in ("mixed", "conflict"):
        bad = (pa != pb) if cond == "mixed" else (pa == pb)
        rows = torch.arange(bs)
        ra = rows[bad & (side == 0)]; rb = rows[bad & (side == 1)]
        x[ra, tA[ja[ra]]] *= -1; x[rb, tB[jb[rb]]] *= -1
        pa = x[:, SA].prod(1); pb = x[:, SB].prod(1)
        y = pa
    elif cond == "A": y = pa
    elif cond == "B": y = pb
    else: raise ValueError(cond)
    return x, y

class TwoTower(nn.Module):
    """Positive control: tower 1 sees only the first half of the bits, tower 2 only the second
    half; outputs add. With S_A in the first half and S_B in the second, the two strategies can
    interact only through the shared error, so H1 holds by construction."""
    def __init__(s, n, w, split=None, t1_all=False):
        super().__init__(); s.h = n // 2 if split is None else split; s.t1_all = t1_all
        s.a = MLP(n if t1_all else s.h, w // 2); s.b = MLP(n - s.h, w // 2)
    def forward(s, x): return s.a(x if s.t1_all else x[:, :s.h]) + s.b(x[:, s.h:])

class MLP(nn.Module):
    def __init__(s, n, w, depth=1):
        super().__init__()
        L = []; d = n
        for _ in range(depth): L += [nn.Linear(d, w), nn.ReLU()]; d = w
        s.f = nn.Sequential(*L); s.out = nn.Linear(d, 1)
    def forward(s, x): return s.out(s.f(x)).squeeze(-1)

def run(cfg):
    torch.set_num_threads(1)
    n, SA, SB = cfg["n"], cfg["SA"], cfg["SB"]
    torch.manual_seed(cfg["init_seed"])
    lin = cfg.get("lin"); nin = n + (lin["d"] if lin else 0)
    m = TwoTower(nin, cfg["width"], cfg.get("split"), cfg.get("t1_all", False)) if cfg.get("arch") == "twotower" else MLP(nin, cfg["width"], cfg.get("depth", 1))
    opt = torch.optim.SGD(m.parameters(), lr=cfg["lr"], momentum=cfg.get("mom", 0.0), weight_decay=cfg.get("wd", 0.0))
    g = torch.Generator().manual_seed(cfg["data_seed"])
    gp = torch.Generator().manual_seed(12345)
    probes = {k: sample(n, SA, SB, k, 2000, gp, lin) for k in ["A", "B", "conflict", "mixed"]}
    if lin:   # cue-ablation probe: parity data with the linear block zeroed (isolates the parity pathway's output)
        xa, ya = sample(n, SA, SB, "A", 2000, gp, lin); xa = xa.clone(); xa[:, n:] = 0; probes["A0"] = (xa, ya)
    log = []; t0 = time.time()
    for step in range(cfg["steps"] + 1):
        if step % cfg["eval_every"] == 0:
            with torch.no_grad():
                r = {"step": step}
                for k, (xp, yp) in probes.items():
                    p = torch.sign(m(xp))

                    r[{"A":"accA","B":"accB","conflict":"prefA","mixed":"accM","A0":"accA0"}[k]] = (p == yp).float().mean().item()
                    r["c" + (k if k == "A0" else k[0].upper())] = torch.sigmoid(-yp * m(xp)).mean().item()
                with torch.no_grad():
                    yp, fp = probes["conflict"][1], m(probes["conflict"][0])
                    r["mA"] = (fp * yp).mean().item()        # mean signed margin toward A on conflict inputs
                log.append(r)
            if cfg.get("early_stop") and step > 0:
                last = log[-1]
                if last["accM"] > 0.99 and len(log) > cfg["early_stop"]:
                    if all(l["accM"] > 0.99 for l in log[-cfg["early_stop"]:]): break
        x, y = sample(n, SA, SB, cfg["cond"], cfg["bs"], g, lin)
        loss = torch.nn.functional.softplus(-y * m(x)).mean() if cfg.get("loss", "logistic") == "logistic" \
            else torch.clamp(1 - y * m(x), min=0).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return {"cfg": cfg, "log": log, "secs": time.time() - t0}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cfg", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); cfg = json.loads(a.cfg)
    json.dump(run(cfg), open(a.out, "w"))
