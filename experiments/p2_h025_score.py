"""H-025 scorer (pre-registered FINDINGS 2026-12-13 04:45). Pooled T = E(a1) - E(shuffled) per kind and map;
bootstrap over twins (2000 resamples, seed 0)."""
import glob, json, sys
import numpy as np
Q = {"qwen0.5b", "qwen1.5b", "qwen3b"}
run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-integration-latent-taskmap-test"
by = {}
for p in glob.glob(f"{run}/B_*.json"):
    R = json.load(open(p)); B = R["B"]
    for r in R["rows"]:
        d = r["own_P"] - r["own_Q"]
        if abs(d) < 0.5:
            continue
        for k, c in r["cells"].items():
            pa = k.split("|"); A = pa[0]; mk = pa[2] if len(pa) > 2 else "bank"
            kind = "self" if A == B else ("family" if A in Q and B in Q else "cross")
            g = "self" if kind == "self" else f"{kind}_{mk}"
            by.setdefault((r["world"], r["flipped"]), {}).setdefault(g, []).append((c["a1.0"] - c["shuffled"]) / d)
keys = list(by)
def S(ks, g):
    v = [x for k in ks for x in by[k].get(g, [])]
    return np.mean(v)
groups = ["self", "family_bank", "family_task", "cross_bank", "cross_task"]
pt = {g: S(keys, g) for g in groups}
rng = np.random.default_rng(0); bs = []
for _ in range(2000):
    ks = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
    s = {g: S(ks, g) for g in groups}
    bs.append([s[g] for g in groups] + [s["cross_task"] / s["self"], s["cross_task"] - s["cross_bank"]])
bs = np.array(bs)
for i, g in enumerate(groups):
    print(f"{g:12s} {pt[g]:+.3f}  [{np.percentile(bs[:, i], 2.5):+.3f}, {np.percentile(bs[:, i], 97.5):+.3f}]")
ratio, diff = pt["cross_task"] / pt["self"], pt["cross_task"] - pt["cross_bank"]
print(f"ratio cross_task/self {ratio:.3f} [{np.percentile(bs[:, -2], 2.5):.3f}, {np.percentile(bs[:, -2], 97.5):.3f}]")
print(f"task-bank cross {diff:+.3f} [{np.percentile(bs[:, -1], 2.5):+.3f}, {np.percentile(bs[:, -1], 97.5):+.3f}]  n twins {len(keys)}")
print("P1", pt["self"] >= 0.30, "| P2", ratio >= 0.75, "| P3", diff >= 0.15, "| KILL", ratio < 0.5)
