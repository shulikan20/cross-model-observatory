"""POST-HOC diagnostics for the E1 positive-control failure (exploratory, not pre-registered)."""
import sys, itertools, numpy as np
sys.path.insert(0, "analysis"); from e1_analysis import load, adopted
idx = load("E1_main"); idx.update(load("E1_control"))
def pr(a, b): return None if a == b else ("A" if a < b else "B")
for arch, w in [("mlp", 32), ("mlp", 128), ("mlp", 512), ("twotower", 128)]:
    inits = sorted({k[2] for k in idx if k[0] == arch and k[1] == w}); S = [0, 1, 2]
    iso_iso, mix_mix, cross, same, tie_rate = [], [], [], [], []
    for i in inits:
        g = {s: idx[(arch, w, i, s)] for s in S}
        P = {s: pr(g[s]["A"]["TA"], g[s]["B"]["TB"]) for s in S}
        W = {s: adopted(g[s]["mixed"]["pref"]) for s in S}
        tie_rate += [P[s] is None for s in S]
        for r1, r2 in itertools.permutations(S, 2):
            if P[r1] and P[r2]: iso_iso.append(P[r1] == P[r2])
            if W[r1] in "AB" and W[r2] in "AB": mix_mix.append(W[r1] == W[r2])
            if P[r2] and W[r1] in "AB": cross.append(P[r2] == W[r1])
        for s in S:
            if P[s] and W[s] in "AB": same.append(P[s] == W[s])
    print(f"{arch:8s} w{w:<4} iso-iso agreement {np.mean(iso_iso):.3f} (n={len(iso_iso)}) | mixed-mixed {np.mean(mix_mix):.3f} | "
          f"iso->mixed same stream {np.mean(same):.3f}  other stream {np.mean(cross):.3f} | iso ties {np.mean(tie_rate):.3f}")
