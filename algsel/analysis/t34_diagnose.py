"""T34a (exploratory): what changes inside the transformer when there is nothing learnable?
Follows alone / random labels / half-cue and prints internal quantities, median over initialisations."""
import sys, torch, numpy as np; sys.path.insert(0, "src")
from concurrent.futures import ProcessPoolExecutor
from parity_race import BitTF, sample
from pardrive import Drive
N, SA, SB, LIN = 12, [0, 1, 2], [5, 6, 7], dict(d=10, alpha=.1); AT = [0, 100, 250, 500, 1000, 2000]
def probe(m, X):
    q = {}; hk = {}
    H = []
    for i, b in enumerate(m.blocks):
        H.append(b.mlp[0].register_forward_hook(lambda mod, a, o, i=i: hk.__setitem__(f"pre{i}", o.detach())))
        H.append(b.mlp.register_forward_hook(lambda mod, a, o, i=i: hk.__setitem__(f"mlp{i}", o.detach())))
        H.append(b.att.register_forward_hook(lambda mod, a, o, i=i: hk.__setitem__(f"att{i}", o[0].detach())))
        H.append(b.register_forward_hook(lambda mod, a, o, i=i: hk.__setitem__(f"res{i}", o.detach())))
    with torch.no_grad(): f = m(X)
    for h in H: h.remove()
    q["f_mean"] = f.mean().item(); q["f_sd"] = f.std().item()
    for i, b in enumerate(m.blocks):
        for t, sl in (("bits", slice(0, N)), ("read", slice(N, N + 1))):
            q[f"act{i}_{t}"] = (hk[f"pre{i}"][:, sl] > 0).float().mean().item()          # share of GELU units switched on
        for k in ("att", "mlp", "res"):
            v = hk[f"{k}{i}"][:, -1]; q[f"{k}{i}_norm"] = v.norm(dim=1).mean().item(); q[f"{k}{i}_var"] = (v - v.mean(0)).norm(dim=1).mean().item()
    for n_, p in m.named_parameters():
        if n_ in ("out.weight", "out.bias", "val", "pos") or "mlp" in n_ and "weight" in n_ or "in_proj_weight" in n_: q["w_" + n_] = p.norm().item()
    q["ln_gain"] = m.ln.weight.norm().item(); q["ln_bias"] = m.ln.bias.norm().item()
    return q
def one(a):
    arm, seed = a; torch.set_num_threads(1); torch.manual_seed(seed); m = BitTF(N, 10); g = torch.Generator().manual_seed(0); ga = torch.Generator().manual_seed(5555)
    X = sample(N, SA, SB, "A", 2000, torch.Generator().manual_seed(1), LIN)[0]; X[:, N:] = 0
    dr = Drive(sample, N, SA, SB, dict(d=10, alpha=0.), 4096)
    if arm in ("center", "meanfix", "both"): m.repair(["center", "meanfix"] if arm == "both" else [arm], X)
    opt = torch.optim.SGD(m.parameters(), lr=.003, momentum=.9); R = []
    for t in range(AT[-1] + 1):
        if t in AT: d = dr(m, .5); R.append({**probe(m, X), "K_hid": d["K_hid"], "K_out": d["K_out"], "r": d["r"]})
        bs = 32 if arm == "half-cue" else 64
        x, y = sample(N, SA, SB, "R" if arm == "random" else "A", bs, g, LIN); x[:, N:] = 0; F = torch.nn.functional
        loss = F.softplus(-y * m(x)).mean()
        if arm == "half-cue": xq, yq = sample(N, SA, SB, "B", 32, ga, LIN); loss = (loss + F.softplus(-yq * m(xq)).mean()) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return arm, R
if __name__ == "__main__":
    ARMS = sys.argv[1].split(",") if len(sys.argv) > 1 else ("random", "alone", "half-cue")
    jobs = [(a, 18000 + s) for a in ARMS for s in range(6)]
    with ProcessPoolExecutor(4) as p: res = list(p.map(one, jobs))
    for arm in ARMS:
        rs = [r for a, r in res if a == arm]; print("\n" + arm + "\n" + " " * 28 + "".join(f"{t:>10d}" for t in AT))
        for k in rs[0][0]: print(f"{k:28s}" + "".join(f"{np.median([r[i][k] for r in rs]):10.3g}" for i in range(len(AT))))
