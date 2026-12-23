"""T53 (LOG.md): does step noise decide whether a cue helps or hinders the parity? F = log(T_nocue / T_cue), same network, batch and repair."""
import json, glob, numpy as np
S = range(20500, 20520); BS = (32, 128, 512); CUES = ("cue0.8", "cue1.0")
def load(d="runs/T53_noise_sign/raw"):
    D = {}
    for f in glob.glob(d + "/*.json"):
        r = json.load(open(f)); D[r["cfg"]["arm"], r["cfg"]["bs"], r["cfg"]["init_seed"]] = r
    assert len(D) == 360, len(D); return D
def t(r): return next((max(l["step"], 25) for l in r["log"] if l["accA0"] >= .9), r["cfg"]["steps"])
def effect(T, cue, bs, rep=""): return np.log(T["nocue" + rep, bs] / T[cue + rep, bs])     # above 0: the cue helps
def ci(v, B): b = np.median(np.asarray(v)[B], 1); return np.median(v), *np.percentile(b, [2.5, 97.5])
def show(tag, v, B): m, l, h = ci(v, B); print(f"{tag:44s} {m:+.2f} [{l:+.2f}, {h:+.2f}] x{np.exp(m):.2f}, above 0 in {(np.asarray(v) > 0).sum()}/{len(v)}"); return m, l, h
if __name__ == "__main__":
    D = load(); B = np.random.default_rng(0).integers(0, 20, (10000, 20)); R = ("", "+meangrad")
    T = {(a + r, b): np.array([t(D[a + r, b, s]) for s in S]) for a in ("nocue",) + CUES for r in R for b in BS}
    for k in sorted(T, key=str): print(f"{k[0]:18s} batch {k[1]:3d} median T {np.median(T[k]):.0f}, never {(T[k] == 10000).sum()}")
    F = {(c, b, r): effect(T, c, b, r) for c in CUES for b in BS for r in R}
    for k in F: show(f"F {k[0]}{k[2]} batch {k[1]}", F[k], B)
    c = "cue0.8"
    p1 = show("P1 plain, batch 32", F[c, 32, ""], B); print("  ", "MET" if p1[1] > 0 else "NOT MET")
    p2 = show("P2 gradient centred, batch 32", F[c, 32, R[1]], B); print("  ", "MET" if p2[2] < 0 else "KILL" if p2[1] > 0 and p2[0] >= p1[0] / 2 else "undecided")
    d = show("P3 plain, batch 32 minus 512", F[c, 32, ""] - F[c, 512, ""], B); m5 = np.median(F[c, 512, ""])
    print("  ", "MET" if d[1] > 0 and m5 <= 0 else "difference only" if d[1] > 0 else "KILL")
