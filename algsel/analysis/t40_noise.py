"""T40: is the growth of the final state's common part driven by step noise? Random labels, batch sizes 16-1024, SGD 0.003 momentum 0.9, 500 steps.
"center": the initial output is subtracted, so random labels have zero expected gradient at the start and only noise is left."""
import sys, json, time, torch, numpy as np; sys.path.insert(0, "src")
from concurrent.futures import ProcessPoolExecutor
from parity_race import BitTF, sample
N, SA, SB, LIN = 16, [0, 1, 2], [5, 6, 7], dict(d=10, alpha=.1); BS = [16, 64, 256, 1024]; AT = [0, 100, 250, 500]
def state(m, X):
    h = []; k = m.ln.register_forward_pre_hook(lambda mod, a: h.append(a[0].detach()))
    with torch.no_grad(): m(X)
    k.remove(); z = h[0]; return z.mean(0).pow(2).sum().item(), (z - z.mean(0)).pow(2).sum(1).mean().item()
def one(a):
    arm, bs, seed = a; torch.set_num_threads(1); torch.manual_seed(seed); m = BitTF(N, 10); g = torch.Generator().manual_seed(0)
    X = sample(N, SA, SB, "A", 2000, torch.Generator().manual_seed(1), LIN)[0]; X[:, N:] = 0
    if arm == "center": m.repair(["center"], X)
    opt = torch.optim.SGD(m.parameters(), lr=.003, momentum=.9); R = []
    for t in range(AT[-1] + 1):
        if t in AT: R.append(state(m, X))
        x, y = sample(N, SA, SB, "R", bs, g, LIN); x[:, N:] = 0
        opt.zero_grad(); torch.nn.functional.softplus(-y * m(x)).mean().backward(); opt.step()
    return arm, bs, seed, R
if __name__ == "__main__":
    jobs = [(a, b, 19000 + s) for b in BS[::-1] for a in ("center", "plain") for s in range(12)]
    with ProcessPoolExecutor(4) as p: res = list(p.map(one, jobs))
    json.dump(res, open("runs/T40_noise.json", "w"))
    for arm in ("center", "plain"):
        G = np.array([[next(r[3][-1][0] - r[3][0][0] for r in res if r[:3] == (arm, b, 19000 + s)) for b in BS] for s in range(12)])
        T = np.array([[[r[3] for r in res if r[:3] == (arm, b, 19000 + s)][0] for b in BS] for s in range(12)])
        print(f"\n{arm}: median squared length of the common part at steps {AT}; then of the input-specific part")
        for i, b in enumerate(BS): print(f"  batch {b:5d}", np.round(np.median(T[:, i, :, 0], 0), 2), np.round(np.median(T[:, i, :, 1], 0), 2), f"growth of common part {np.median(G[:, i]):.3f}, networks with growth <= 0: {(G[:, i] <= 0).sum()}")
        S = np.array([np.polyfit(np.log(BS), np.log(np.maximum(v, 1e-6)), 1)[0] for v in G]); B = np.random.default_rng(0).integers(0, 12, (10000, 12)); q = np.percentile(np.median(S[B], 1), [2.5, 97.5])
        print(f"  log-log slope of growth against batch size: median {np.median(S):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}]")
