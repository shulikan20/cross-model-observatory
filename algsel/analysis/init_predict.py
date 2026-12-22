"""EXPLORATORY E4-init: predict same-kind race outcomes (E1b) from initial weights only.
Score_S = initial correlation E_x[f0(x) chi_S(x)] in closed form: for each hidden unit, sum over the 8 sign patterns of x_S,
with the other 27 inputs approximated by a Gaussian (CLT): E[relu(c+Z)] = c*Phi(c/s) + s*phi(c/s).
Also a 'unit alignment' score sum_j |a_j| * |coef_j,S|. Compare to (i) isolated race (T_A < T_B, median over data seeds)
and (ii) mixed adoption."""
import sys, json, glob, collections, itertools, numpy as np, torch
sys.path.insert(0, "src"); sys.path.insert(0, "analysis")
from parity_race import MLP
from scipy.stats import norm
import e1b_analysis as E   # interpolated times

def scores(seed, width, S_list, n=30):
    torch.manual_seed(seed); m = MLP(n, width)
    W = m.f[0].weight.detach().double().numpy(); b = m.f[0].bias.detach().double().numpy(); a = m.out.weight.detach().double().numpy()[0]
    out = {}
    for name, S in S_list.items():
        rest = [i for i in range(n) if i not in S]; s = np.sqrt((W[:, rest] ** 2).sum(1))
        coef = np.zeros(width)
        for xs in itertools.product([-1, 1], repeat=3):
            c = W[:, S] @ np.array(xs) + b; chi = np.prod(xs)
            coef += chi * (c * norm.cdf(c / s) + s * norm.pdf(c / s)) / 8
        out[name] = dict(corr=float(a @ coef), align=float(np.abs(a) @ np.abs(coef)), align2=float(np.sqrt(((a * coef) ** 2).sum())))
    return out

idx = E.E.load("E1b_main")
S = {"A": [0, 1, 2], "B": [15, 16, 17]}
for w in (32, 128, 512):
    inits = sorted({k[2] for k in idx if k[0] == "mlp" and k[1] == w})
    res = collections.defaultdict(list)
    for i in inits:
        sc = scores(i, w, S)
        g = [idx[("mlp", w, i, s)] for s in (0, 1, 2)]
        TA = np.median([x["A"]["TA"] for x in g]); TB = np.median([x["B"]["TB"] for x in g])
        adopt = [("A" if x["mixed"]["pref"] > 0.75 else "B" if x["mixed"]["pref"] < 0.25 else None) for x in g]
        isoA = TA < TB
        for key in ("corr", "align", "align2"):
            pA = abs(sc["A"][key]) > abs(sc["B"][key])
            res[key + "_iso"].append(pA == isoA)
            res[key + "_mix"] += [pA == (a == "A") for a in adopt if a]
        res["ratio"].append((np.log(abs(sc["A"]["align2"]) / abs(sc["B"]["align2"])), np.log(TB / TA)))
    r = np.array(res["ratio"]); rho = np.corrcoef(r[:, 0], r[:, 1])[0, 1]
    from scipy.stats import spearmanr
    print(f"width {w} (n_inits={len(inits)}): " + "  ".join(f"{k} {np.mean(v):.2f}" for k, v in res.items() if k != "ratio")
          + f" | Spearman(log align2 ratio, log T_B/T_A) {spearmanr(r[:,0], r[:,1]).correlation:+.2f}")
