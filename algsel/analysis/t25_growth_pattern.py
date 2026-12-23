"""T25: does the cue's output growth land where the hard task needs it? See LOG 2026-12-23 (02:00 UTC)."""
import os, sys, json, numpy as np, torch
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from parity_race import MLP, sample_lin
import img_race as I
SA, LIN = [0, 1, 2], dict(d=10, alpha=0.15); F = torch.nn.functional
SET = {"pairs": dict(nin=392, lr=.03, thr=.70, cap=6000), "parity": dict(nin=34, lr=.1, thr=.90, cap=12000)}
def batch(task, cond, g, bs=64):
    if task == "parity": return sample_lin(24, SA, cond, bs, g, **LIN)
    X, Y = I.data()["train"]; i, j = (torch.randint(0, len(X), (bs,), generator=g) for _ in range(2)); c = torch.randint(0, 2, (bs,), generator=g).float() * 2 - 1
    return I.patch(torch.cat([X[i], X[j]], 1), c, 2, .1), c if cond == "B" else Y[i] * Y[j]
def train(m, task, cond, steps, seed, test=None):
    S = SET[task]; opt = torch.optim.SGD(m.parameters(), lr=S["lr"]); g = torch.Generator().manual_seed(seed)
    for t in range(steps + 1):
        if test and t % 25 == 0:
            with torch.no_grad():
                if ((m(test[0]) > 0) == (test[1] > 0)).float().mean() >= S["thr"]: return t
        x, y = batch(task, cond, g); loss = F.softplus(-y * m(x)).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return steps
def one(a):
    task, s = a; torch.set_num_threads(1); torch.manual_seed(s); m = MLP(SET[task]["nin"], 256); init = {k: v.clone() for k, v in m.state_dict().items()}
    if task == "parity": x, y = sample_lin(24, SA, "A", 4000, torch.Generator().manual_seed(12345), **LIN); x[:, 24:] = 0
    else: X, y = I.pairs("test", 5000); x = I.patch(X, torch.zeros(len(X)), 2, .1)
    train(m, task, "B", 1600, 1); a0, a1 = init["out.weight"], m.out.weight.detach().abs(); r = a1.norm() / a0.norm(); sg = torch.sign(a0)
    p = torch.randperm(256, generator=torch.Generator().manual_seed(s)); W = {"unchanged": a0, "pattern": a1 * sg, "even": a0 * r, "shuffled": a1[:, p] * sg}
    o = {"task": task, "seed": s, "growth": r.item(), "eff_units": (a1.pow(2).sum() ** 2 / a1.pow(4).sum()).item(), "eff_units0": (a0.pow(2).sum() ** 2 / a0.pow(4).sum()).item()}
    for k, w in W.items(): m.load_state_dict({**init, "out.weight": w}); o[k] = train(m, task, "A", SET[task]["cap"], 0, (x, y))
    return o
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(one, [(t, s) for s in range(18000, 18012) for t in SET]))
    json.dump(R, open("runs/T25_results.json", "w"), indent=1); rng = np.random.default_rng(0)
    for t in SET:
        Q = [o for o in R if o["task"] == t]; med = lambda k: np.median([o[k] for o in Q])
        print(f"{t}: growth x{med('growth'):.1f}, effective units {med('eff_units0'):.0f} -> {med('eff_units'):.0f} of 256, T unchanged {med('unchanged'):.0f}, at cap {sum(o[k] >= SET[t]['cap'] for o in Q for k in ('unchanged','pattern','even','shuffled'))}")
        v = {k: np.array([np.log(o["unchanged"] / o[k]) for o in Q]) for k in ("pattern", "even", "shuffled")}; ix = rng.integers(0, len(Q), (10000, len(Q)))
        for k in v: b = np.percentile(np.median(v[k][ix], 1), [2.5, 97.5]); print(f"   {k:8s} speed-up x{np.exp(np.median(v[k])):.2f} [{np.exp(b[0]):.2f}, {np.exp(b[1]):.2f}]")
        f = lambda z, k: np.median(z[k], -1) / np.median(z["even"], -1)
        for k in ("pattern", "shuffled"): b = np.percentile(f({q: v[q][ix] for q in v}, k), [2.5, 97.5]); print(f"   {k} / even (log speed-up): {f(v, k):.2f} [{b[0]:.2f}, {b[1]:.2f}]")
