"""Image version of the race: hard strategy = odd vs even MNIST digit (14x14, mean-pooled); cue = a corner patch whose
sign votes for the label. Conditions as in parity_race: mixed (patch agrees with y with probability lam), A (patch
random), B (label follows the patch only, lam), R (random labels). Logs the same keys, so the rule analysis is shared:
accA0 = test accuracy on digits with the patch removed; accB = test accuracy of following the patch."""
import os, time, numpy as np, torch
from parity_race import MLP, s_act
from pardrive import Drive
_D = {}; _P = {}
def data():
    if not _D:
        z = np.load(os.path.join(os.path.dirname(__file__), "..", "data", "mnist.npz"), allow_pickle=False)
        for s in ("train", "test"):
            x = torch.tensor(z[f"x_{s}"]).float()[:, None] / 255; x = torch.nn.functional.avg_pool2d(x, 2).flatten(1) - 0.13
            _D[s] = (x, torch.tensor(z[f"y_{s}"].astype(np.int64)) % 2 * 2.0 - 1)
    return _D
def pairs(split, n=None, seed=7):
    """Two digits side by side (392 inputs); label = product of their odd/even signs. No single digit predicts it."""
    if (split, n) not in _P:
        X, Y = data()[split]; g = torch.Generator().manual_seed(seed); n_ = n or len(X); i, j = (torch.randint(0, len(X), (n_,), generator=g) for _ in range(2))
        _P[split, n] = (torch.cat([X[i], X[j]], 1), Y[i] * Y[j])
    return _P[split, n]
def patch(x, c, size, amp):
    """Write amp*c into the top-left size x size corner (c=0 removes the patch)."""
    x = x.clone(); v = x[:, :196].view(-1, 14, 14); v[:, :size, :size] = (amp * c)[:, None, None]; return x
class ImgDrive(Drive):
    def __init__(s, size, amp, N, seed=2024, chunk=None, pair=False, quads=False):
        g = torch.Generator().manual_seed(seed); X, Y = pairs("train") if pair else data()["train"]; s.chunk = chunk; s.h = []; perm = torch.randperm(len(X), generator=g)
        if pair and quads:      # each quad = all 4 combinations of (odd, even) left and right digits: single-digit effects cancel exactly
            X, Y = data()["train"]; O, E = (torch.nonzero(Y == v)[:, 0] for v in (1., -1.)); k = N // 8
            O, E = O[torch.randperm(len(O), generator=g)], E[torch.randperm(len(E), generator=g)]
            for h in range(2):
                L, R = [(P[(2 * h) * k:(2 * h + 1) * k], v) for P, v in ((O, 1.), (E, -1.))], [(P[(2 * h + 1) * k:(2 * h + 2) * k], v) for P, v in ((O, 1.), (E, -1.))]
                x = torch.cat([torch.cat([X[i], X[j]], 1) for i, _ in L for j, _ in R]); y = torch.cat([torch.full((k,), u * v) for _, u in L for _, v in R])
                x, y = x.repeat(2, 1), y.repeat(2); c = torch.ones(len(y)); c[len(y) // 2:] = -1; s.h.append((patch(x, c, size, amp), y, c))
            return
        for h in range(2):      # disjoint halves, balanced labels, each image with both patch signs
            p = perm[h::2]; idx = torch.cat([p[Y[p] == v][:N // 4] for v in (-1., 1.)]).repeat(2); c = torch.ones(len(idx)); c[len(idx) // 2:] = -1
            s.h.append((patch(X[idx], c, size, amp), Y[idx], c))
def run(cfg):
    torch.set_num_threads(1); torch.manual_seed(cfg["init_seed"]); s_act[0] = "relu"; sz, amp, lam, cond = cfg["size"], cfg["amp"], cfg.get("lam", 1.0), cfg["cond"]
    pair = cfg.get("pair", False)
    m = MLP(392 if pair else 196, cfg["width"], cfg.get("depth", 1)); (X, Y), (Xt, Yt) = data()["train"], pairs("test", 5000) if pair else data()["test"]
    if cfg.get("out_scale"):
        with torch.no_grad(): m.out.weight.mul_(cfg["out_scale"])
    opt = torch.optim.Adam(m.parameters(), lr=cfg["lr"]) if cfg["opt"] == "adam" else torch.optim.SGD(m.parameters(), lr=cfg["lr"])
    g = torch.Generator().manual_seed(cfg["data_seed"]); gp = torch.Generator().manual_seed(12345)
    ct = torch.randint(0, 2, (len(Xt),), generator=gp).float() * 2 - 1
    probes = {"accA0": (patch(Xt, 0 * ct, sz, amp), Yt), "accA": (patch(Xt, ct, sz, amp), Yt), "accB": (patch(Xt, ct, sz, amp), ct), "prefA": (patch(Xt, -Yt, sz, amp), Yt)}
    pd = cfg.get("pdiag"); drive = pd and ImgDrive(sz, amp, pd["n"], chunk=pd.get("chunk"), pair=pair, quads=pd.get("quads", False)); log, pdlog, t0 = [], [], time.time()
    for step in range(cfg["steps"] + 1):
        if pd and step % pd["every"] == 0 and step <= pd["until"]: pdlog.append({"step": step, **drive(m, pd["lam"])})
        if step % cfg["eval_every"] == 0:
            with torch.no_grad(): log.append({"step": step, **{k: (torch.sign(m(x)) == y).float().mean().item() for k, (x, y) in probes.items()}, "a_norm": m.out.weight.norm().item()})
            if cfg.get("stop_A0") and len(log) >= 3 and all(l["accA0"] >= cfg["stop_A0"] for l in log[-3:]): break
        i = torch.randint(0, len(X), (cfg["bs"],), generator=g); xb, y = X[i], Y[i]
        if pair: j = torch.randint(0, len(X), (cfg["bs"],), generator=g); xb, y = torch.cat([xb, X[j]], 1), y * Y[j]
        c = torch.randint(0, 2, y.shape, generator=g).float() * 2 - 1; flip = torch.where(torch.rand(y.shape, generator=g) < lam, 1.0, -1.0)
        if cond == "mixed": c = y * flip
        elif cond == "B": y = c * flip
        elif cond == "R": y = flip * 0 + torch.randint(0, 2, y.shape, generator=g).float() * 2 - 1
        loss = torch.nn.functional.softplus(-y * m(patch(xb, c, sz, amp))).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return {"cfg": cfg, "log": log, "pdiag": pdlog, "secs": time.time() - t0}
