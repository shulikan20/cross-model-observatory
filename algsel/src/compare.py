"""G1 pilot (docs/09_protocol_G1.md): do common comparison methods tell networks with the same strategy from networks with different ones?
All maps are fitted and scored on inputs where both strategies give the right answer, so behaviour there is the same.
python src/compare.py train|pairs --out runs/G1 --procs N"""
import argparse, json, os, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
import tf_race, parity_race

class Seq:
    """Copying from context (0) against lookup in the weights (1); 3-layer transformer; each network trained on its own strategy's data."""
    V, L, K, sites, chance = 32, 16, 20, (1, 2, 3), 1 / 32
    pi = tf_race.make_pi(32, 20)
    def net(s): return tf_race.TF(s.V, s.L, 64, 2, 3, s.K)
    def data(s, cond, n, seed):
        g = torch.Generator().manual_seed(seed)
        if cond == "neutral":   # uniform over the input space; needs no knowledge of the strategies
            x = torch.randint(0, s.V, (n, s.L), generator=g); x[:, 0] = s.V + torch.randint(0, s.K, (n,), generator=g); return x, None
        x, a, r, p = tf_race.sample(cond, n, s.V, s.L, s.pi, g); return x, a
    def states(s, m, x):
        z = m.emb(x) + m.pos[:x.shape[1]]; o = {}
        for i, b in enumerate(m.blocks): z = b(z, m.mask); o[i + 1] = z
        return o
    def rest(s, m, site, z):
        for b in m.blocks[site:]: z = b(z, m.mask)
        return m.out(m.ln(z[:, -1]))
    def out(s, m, x): return m(x)
    def pred(s, lo): return lo.argmax(-1)
    def loss(s, lo, y): return F.cross_entropy(lo, y)
    def train(s, kind, seed):
        torch.manual_seed(seed); m = s.net(); g = torch.Generator().manual_seed(seed + 100000); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        for _ in range(4000):
            x, y = tf_race.sample(("I", "P")[kind], 64, s.V, s.L, s.pi, g)[:2]; opt.zero_grad(); s.loss(m(x), y).backward(); opt.step()
        return m

class Par:
    """Two parities on different bits; MLP; every network sees the same kind of data (both valid) and settles on one by itself."""
    n, SA, SB, sites, chance = 30, [0, 1, 2], [15, 16, 17], (1,), .5
    def net(s): return parity_race.MLP(s.n, 128)
    def data(s, cond, n, seed):
        x, y = parity_race.sample(s.n, s.SA, s.SB, {"neutral": "R"}.get(cond, cond), n, torch.Generator().manual_seed(seed)); return x, None if cond == "neutral" else y
    def states(s, m, x): return {1: m.f(x)[:, None]}
    def rest(s, m, site, z): return m.out(z[:, -1]).squeeze(-1)
    def out(s, m, x): return m(x)
    def pred(s, lo): return torch.sign(lo)
    def loss(s, lo, y): return F.softplus(-y * lo).mean()
    def train(s, kind, seed):
        torch.manual_seed(seed); m = s.net(); g = torch.Generator().manual_seed(seed + 100000); opt = torch.optim.SGD(m.parameters(), lr=.1); ok = 0
        for t in range(30001):
            if t % 200 == 0:
                with torch.no_grad(): ok = ok + 1 if (s.pred(m(s.xv)) == s.yv).float().mean() > .99 else 0
                if ok >= 10: break
            x, y = parity_race.sample(s.n, s.SA, s.SB, "mixed", 32, g); opt.zero_grad(); s.loss(m(x), y).backward(); opt.step()
        return m
    def __init__(s): s.xv, s.yv = s.data("mixed", 1000, 5)

TB = {"seq": Seq, "par": Par}
def behaviour(tb, m):
    """accuracy where both strategies agree, and share of conflict inputs answered with strategy 0"""
    with torch.no_grad():
        x, y = tb.data("mixed", 2000, 11); c, y0 = tb.data("conflict", 2000, 12)   # conflict labels follow strategy 0 in both testbeds
        return (tb.pred(tb.out(m, x)) == y).float().mean().item(), (tb.pred(tb.out(m, c)) == y0).float().mean().item()

def cka(X, Y):
    X, Y = X - X.mean(0), Y - Y.mean(0); return ((X.T @ Y).pow(2).sum() / ((X.T @ X).norm() * (Y.T @ Y).norm())).item()
def rsa(X, Y, n=400):
    iu = torch.triu_indices(n, n, 1); d = lambda Z: 1 - torch.corrcoef(Z[:n])[iu[0], iu[1]]
    rk = lambda v: torch.argsort(torch.argsort(v)).double(); return torch.corrcoef(torch.stack([rk(d(X)), rk(d(Y))]))[0, 1].item()
def ridge(X, Y, lam=1e-3):
    """affine map X -> Y, rows are samples"""
    mx, my = X.mean(0), Y.mean(0); A = (X - mx).double(); C = A.T @ A; W = torch.linalg.solve(C + lam * C.diagonal().mean() * torch.eye(len(C), dtype=torch.double), A.T @ (Y - my).double()).float()
    return lambda Z: (Z - mx) @ W + my

def score(tb, A, B, seed=0):
    """donor A into recipient B; every site"""
    R = {}
    with torch.no_grad():
        xf, yf = tb.data("mixed", 3000, 21); xt, yt = tb.data("mixed", 1000, 22); xb, yb = tb.data("mixed", 1000, 23); xn, _ = tb.data("neutral", 1000, 24)
        af, bf, at, bt, bb, an = (tb.states(m, x) for m, x in ((A, xf), (B, xf), (A, xt), (B, xt), (B, xb), (A, xn))); pbn = tb.pred(tb.out(B, xn)); pan = tb.pred(tb.out(A, xn)); ne = yt != yb
    for l in tb.sites:
        flat = lambda z: z.reshape(-1, z.shape[-1])
        with torch.no_grad():
            r = {"cka": cka(at[l][:, -1], bt[l][:, -1]), "rsa": rsa(at[l][:, -1], bt[l][:, -1])}
            f = ridge(flat(af[l]), flat(bf[l])); acc = lambda z: (tb.pred(tb.rest(B, l, z)) == yt).float().mean().item()
            r["stitch_match"] = acc(f(at[l])); r["neutral_stitch"] = (tb.pred(tb.rest(B, l, f(an[l]))) == pbn).float().mean().item()
            fl = ridge(af[l][:, -1], bf[l][:, -1]); z = bb[l].clone(); z[:, -1] = fl(at[l][:, -1]); r["swap"] = (tb.pred(tb.rest(B, l, z)) == yt)[ne].float().mean().item()
        torch.manual_seed(seed); d = af[l].shape[-1]; T = nn.Linear(d, d); opt = torch.optim.Adam(T.parameters(), lr=3e-3); mu, sd = flat(af[l]).mean(0), flat(af[l]).std() + 1e-6
        for i in range(300):   # stitch trained on the task, as in the usual procedure
            j = torch.randint(0, 3000, (128,)); opt.zero_grad(); tb.loss(tb.rest(B, l, T((af[l][j] - mu) / sd)), yf[j]).backward(); opt.step()
        with torch.no_grad(): r["stitch_task"] = acc(T((at[l] - mu) / sd))
        r["neutral_behaviour"] = (pan == pbn).float().mean().item(); R[l] = r
    return R

def load(tb, path, seed=None):
    if seed is not None: torch.manual_seed(seed)
    m = tb.net()
    if path: m.load_state_dict(torch.load(path, weights_only=True))
    for p in m.parameters(): p.requires_grad_(False)
    return m
def do_train(a):
    name, kind, seed, out = a; torch.set_num_threads(1); f = f"{out}/raw/{name}_{seed}"
    if os.path.exists(f + ".json"): return
    tb = TB[name](); m = tb.train(kind, seed); acc, p0 = behaviour(tb, m); torch.save(m.state_dict(), f + ".pt"); json.dump(dict(tb=name, kind=kind, seed=seed, acc=acc, p0=p0), open(f + ".json", "w"))
def do_pair(a):
    name, d, r, out = a; torch.set_num_threads(1); f = f"{out}/raw/pair_{name}_{d}_{r}.json"
    if os.path.exists(f): return
    tb = TB[name](); null = d >= 90000; A = load(tb, None if null else f"{out}/raw/{name}_{d}.pt", d if null else None); B = load(tb, f"{out}/raw/{name}_{r}.pt")
    json.dump(dict(tb=name, donor=d, rec=r, null=null, s=score(tb, A, B)), open(f + ".tmp", "w")); os.replace(f + ".tmp", f)
def label(j): return None if j["acc"] < .95 else 0 if j["p0"] > .9 else 1 if j["p0"] < .1 else None
SEEDS = [("seq", s % 2, 21000 + s) for s in range(20)] + [("par", 0, 21100 + s) for s in range(30)]; NULLS = range(90000, 90005)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what"); ap.add_argument("--out", default="runs/G1"); ap.add_argument("--procs", type=int, default=4); a = ap.parse_args()
    os.makedirs(a.out + "/raw", exist_ok=True); t0 = time.time()
    if a.what == "train": jobs, fn = [(*j, a.out) for j in SEEDS], do_train
    else:
        J = [json.load(open(f"{a.out}/raw/{n}_{s}.json")) for n, _, s in SEEDS]; jobs, fn = [], do_pair
        for n in TB:
            by = {k: [j["seed"] for j in J if j["tb"] == n and label(j) == k][:10] for k in (0, 1)}; use = by[0] + by[1]
            jobs += [(n, d, r, a.out) for r in use for d in use + list(NULLS)]
    with Pool(a.procs) as p:
        for i, _ in enumerate(p.imap_unordered(fn, jobs)):
            if (i + 1) % 50 == 0: print(f"{i+1}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    print("done", len(jobs), f"{time.time()-t0:.0f}s")
