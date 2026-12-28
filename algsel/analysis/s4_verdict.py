"""S4 (docs/45_protocol_S4.md): verdict.   python analysis/s4_verdict.py"""
import glob, sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np
from s1_split import cue
from src.twins import facts
F, C = facts(); rel = np.array([x["relation"] for x in F]); NAMES = "real, one word swapped, all swapped, invented same answer, invented other answer".split(", ")


def rows(lp, fact, word, W, truth=None):
    """Per fact: accuracy with the real name, one word swapped (cross-fitted), all swapped, invented names (nan where there are none or for product relations)."""
    q = np.zeros(len(lp)); hit = np.zeros(len(lp), bool); T = []
    for i, f in enumerate(fact): n = len(C[rel[f]]); v = np.where(W[rel[f]], lp[i, :n], -np.inf); t = C[rel[f]].index(F[f]["answer"]); q[i] = np.exp(v[t] - np.logaddexp.reduce(v)); hit[i] = v[t] == v.max()
    o = np.argsort(fact, kind="stable"); u, s = np.unique(fact[o], return_index=True)
    for f, i, j in zip(u, s, np.r_[s[1:], len(o)]):
        k = o[i:j]; w = word[k]; m = k[w >= 0]; inv = [hit[k[w == z]].mean() if (w == z).any() and rel[f] not in ("P176", "P178") else np.nan for z in (-3, -4)]; T.append([hit[k[w == -2]][0], cue(q[m], hit[m], word[m]), hit[k[w == -1]].mean(), *inv])
    return u, np.array(T, float)


def table(hub):
    Z = dict(np.load(f"runs/S4_larger/{hub.replace('/', '__')}.npz")); return rows(Z["lp"], Z["fact"], Z["word"], {k[2:]: v for k, v in Z.items() if k.startswith("W_")})


def shares(A, B):
    d = B - A; m = ~np.isnan(d[:, 3]); f = lambda x, y: np.r_[x[:, 1:3].mean(0) / x[:, 0].mean(), y[:, 3:].mean(0) / y[:, 0].mean()]; rng = np.random.default_rng(0); inv = d[m]; b = [f(d[rng.integers(0, len(d), len(d))], inv[rng.integers(0, len(inv), len(inv))]) for _ in range(1000)]
    return d[:, 0].mean(), f(d, inv), np.quantile(b, [.025, .975], 0)


if __name__ == "__main__":
    P = {"Qwen2.5 0.5B to 3B": ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-3B"), "SmolLM2 360M to 1.7B": ("HuggingFaceTB/SmolLM2-360M", "HuggingFaceTB/SmolLM2-1.7B"), "Qwen2.5 0.5B to 1.5B": ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"), "Qwen2.5 1.5B to 3B": ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B")}; T = {}
    for f in sorted(glob.glob("runs/S4_larger/*.npz")):
        h = f.split("/")[-1][:-4].replace("__", "/"); T[h] = table(h); X = T[h][1]; r = X[:, 0] == 1; i = r & ~np.isnan(X[:, 3]); print(f"{h:30s} facts {len(X)}, with invented names {(~np.isnan(X[:, 3])).sum()} | " + ", ".join(f"{n} {v:.3f}" for n, v in zip(NAMES, np.nanmean(X, 0))) + f" | of the right answers also right: one word swapped {X[r, 1].mean():.2f}, invented {X[i, 3].mean():.2f}")
    R = {}
    for k, (a, b) in P.items():
        assert (T[a][0] == T[b][0]).all(); g, s, ci = shares(T[a][1], T[b][1]); R[k] = g, s, ci; print(f"{k:22s} gain {g:.3f} | share: " + ", ".join(f"{n} {v:.2f} [{l:.2f} {u:.2f}]" for n, v, l, u in zip(NAMES[1:], s, *ci)))
    main = [R[k] for k in list(P)[:2]]; ok = {"readable": all(g >= .05 for g, *_ in main), "1 one word": [bool(ci[0][0] > .5) for _, _, ci in main], "2 placebo": [bool(s[1] <= .15) for _, s, _ in main], "3 invented": bool(np.mean([s[2] for _, s, _ in main]) >= .2)}; print(ok, "CONFIRMED" if ok["readable"] and all(ok["1 one word"]) and all(ok["2 placebo"]) and ok["3 invented"] else "NOT CONFIRMED")
