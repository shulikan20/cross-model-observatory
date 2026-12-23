"""T26: learn the hard task after the cue; which layer carries or cancels the benefit? See LOG 2026-12-23 (02:10 UTC)."""
import sys, os, json, numpy as np, torch
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(__file__)); from t25_growth_pattern import MLP, SET, SA, LIN, I, sample_lin, train
ARMS = ("kept", "out_reset", "hid_reset")
def one(a):
    task, s, n = a; torch.set_num_threads(1); torch.manual_seed(s); m = MLP(SET[task]["nin"], 256); init = {k: v.clone() for k, v in m.state_dict().items()}
    if task == "parity": x, y = sample_lin(24, SA, "A", 4000, torch.Generator().manual_seed(12345), **LIN); x[:, 24:] = 0
    else: X, y = I.pairs("test", 5000); x = I.patch(X, torch.zeros(len(X)), 2, .1)
    cap = SET[task]["cap"]; o = {"task": task, "seed": s, "n": n, "scratch": train(m, task, "A", cap, 0, (x, y))}
    m.load_state_dict(init); train(m, task, "B", n, 1); cue = {k: v.clone() for k, v in m.state_dict().items()}; o["growth"] = (cue["out.weight"].norm() / init["out.weight"].norm()).item()
    pick = {"kept": lambda k: cue, "out_reset": lambda k: init if k.startswith("out") else cue, "hid_reset": lambda k: cue if k.startswith("out") else init}
    for arm in ARMS: m.load_state_dict({k: pick[arm](k)[k] for k in init}); o[arm] = train(m, task, "A", cap, 0, (x, y))
    return o
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(one, [(t, s, n) for s in range(18100, 18112) for t in SET for n in (400, 800, 1600)]))
    json.dump(R, open("runs/T26_results.json", "w"), indent=1); rng = np.random.default_rng(0)
    for t in SET:
        for n in (400, 800, 1600):
            Q = [o for o in R if o["task"] == t and o["n"] == n]; s = f"{t:6s} cue {n:4d} steps, growth x{np.median([o['growth'] for o in Q]):.1f}, scratch T {np.median([o['scratch'] for o in Q]):.0f} (capped {sum(o[k] >= SET[t]['cap'] for o in Q for k in ARMS)})"
            for k in ARMS:
                v = np.array([np.log(o["scratch"] / o[k]) for o in Q]); b = np.exp(np.percentile(np.median(v[rng.integers(0, len(v), (10000, len(v)))], 1), [2.5, 97.5])); s += f" | {k} x{np.exp(np.median(v)):.2f} [{b[0]:.2f}, {b[1]:.2f}]"
            print(s)
