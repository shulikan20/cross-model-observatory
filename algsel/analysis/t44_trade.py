"""T44: a random walk driven by step noise depends on learning rate and batch size only through lr^2 / batch. Random labels, initial output subtracted, 500 steps, every network its own data stream."""
import sys, json, torch, numpy as np; sys.path[:0] = ["src", "analysis"]
from concurrent.futures import ProcessPoolExecutor
from t40_noise import N, SA, SB, LIN, state
from parity_race import BitTF, sample
MATCH = [(16, .0015), (64, .003), (256, .006), (1024, .012)]; CONTRAST = [(64, .0015), (64, .006)]
def one(a):
    bs, lr, seed = a; torch.set_num_threads(1); torch.manual_seed(seed); m = BitTF(N, 10); g = torch.Generator().manual_seed(seed + 100000)
    X = sample(N, SA, SB, "A", 2000, torch.Generator().manual_seed(1), LIN)[0]; X[:, N:] = 0; m.repair(["center"], X)
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=.9); s0 = state(m, X)[0]
    for t in range(500):
        x, y = sample(N, SA, SB, "R", bs, g, LIN); x[:, N:] = 0
        opt.zero_grad(); torch.nn.functional.softplus(-y * m(x)).mean().backward(); opt.step()
    return bs, lr, seed, s0, state(m, X)[0]
if __name__ == "__main__":
    S = range(19300, 19312)
    with ProcessPoolExecutor(4) as p: res = list(p.map(one, [(b, l, s) for b, l in MATCH[::-1] + CONTRAST for s in S]))
    json.dump(res, open("runs/T44_trade.json", "w")); G = {(b, l): np.array([r[4] - r[3] for s in S for r in res if r[:3] == (b, l, s)]) for b, l in MATCH + CONTRAST}
    B = np.random.default_rng(0).integers(0, 12, (10000, 12)); ref = G[64, .003]
    for k, v in G.items():
        r = np.log(v / ref); q = np.exp(np.percentile(np.median(r[B], 1), [2.5, 97.5])); print(f"batch {k[0]:5d} rate {k[1]:.4f} {'matched ' if k in MATCH else 'contrast'}: growth {np.median(v):6.2f}, ratio to (64, 0.003) {np.exp(np.median(r)):.2f} [{q[0]:.2f}, {q[1]:.2f}]")
