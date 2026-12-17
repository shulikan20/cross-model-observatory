"""E3R scoring: compare within-model routing maps across PolyPythia seeds.

Usage: python3 experiments/p2_e3r_score.py RUN_DIR [--h089 runs/p2-h089-fp32/score.txt]

Per model (from p2_e3r_routing.py json):
  handover  = relative depth where D_last first reaches 0.5 (linear interpolation), with a bootstrap CI over pairs
  R_mid     = mean redundancy R over relative depth [0.25, 0.75], bootstrap CI over pairs
Across seeds of one size (same L):
  depth-shift statistic: for every seed pair, the integer layer shift k (|k| <= round(0.2 L)) minimising the mean
  squared difference of the stacked D profiles (yy, last, after); gain = 1 - mse(best k) / mse(k = 0).
  noise reference: the same statistic between two bootstrap resamples of ONE seed's pairs (within-seed).
Behaviour profiles: Pearson r of per-year residual curves, cross-seed (same frame) vs within-seed (frame A vs frame B).
"""
import json, os, sys, glob, argparse
import numpy as np

G = ["yy", "last", "after"]


def load(run):
    out = {}
    for p in sorted(glob.glob(os.path.join(run, "*.json"))):
        if p.endswith("score.json"):
            continue
        d = json.load(open(p)); out[d["model"]] = d
    return out


def handover(dlast):
    L = len(dlast)
    for l in range(L):
        if dlast[l] >= 0.5:
            if l == 0:
                return 0.0
            f = (0.5 - dlast[l - 1]) / (dlast[l] - dlast[l - 1])
            return (l - 1 + f) / (L - 1)
    return 1.0


def boot_profiles(d, rng, B=200):
    """Bootstrap resamples of pairs -> arrays [B, group, L]."""
    Dp = {g: np.array(d["D_pairs"][g], dtype=np.float64) for g in G}  # [L, n]
    n = Dp[G[0]].shape[1]
    out = np.empty((B, len(G), d["L"]))
    for b in range(B):
        idx = rng.integers(0, n, n)
        for gi, g in enumerate(G):
            out[b, gi] = Dp[g][:, idx].mean(1)
    return out


def shift_gain(A, Bm, kmax):
    """A, Bm: [group, L]. Returns best shift (B relative to A) and gain vs no shift."""
    L = A.shape[1]
    def mse(k):
        if k >= 0:
            a, b = A[:, k:], Bm[:, :L - k]
        else:
            a, b = A[:, :L + k], Bm[:, -k:]
        return float(np.mean((a - b) ** 2))
    ms = {k: mse(k) for k in range(-kmax, kmax + 1)}
    k = min(ms, key=ms.get)
    return -k,  # positive = B's profile sits deeper than A's
            (1 - ms[k] / ms[0]) if ms[0] > 0 else 0.0, ms[0]


def flat_profile(prof, frame):
    p = prof[frame]
    ys = sorted(p, key=int)
    return np.array([p[y] for y in ys]), ys


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--h089", default="runs/p2-h089-fp32/score.txt")
    a = ap.parse_args()
    M = load(a.run); rng = np.random.default_rng(0)
    per = {}
    for m, d in M.items():
        bs = boot_profiles(d, rng)
        L = d["L"]; lo, hi = int(round(0.25 * (L - 1))), int(round(0.75 * (L - 1)))
        ho = [handover(b[1]) for b in bs]
        Rm = [float(np.mean(b[0][lo:hi + 1] + b[2][lo:hi + 1] - 1)) for b in bs]
        per[m] = dict(L=L, n_pairs=d["n_pairs"], handover=handover(d["D"]["last"]),
                      handover_ci=[float(np.percentile(ho, 2.5)), float(np.percentile(ho, 97.5))],
                      R_mid=float(np.mean(np.array(d["R"])[lo:hi + 1])),
                      R_mid_ci=[float(np.percentile(Rm, 2.5)), float(np.percentile(Rm, 97.5))],
                      R_max=float(np.nanmax(d["R"])), _boot=bs)
    # depth-shift across seeds of one size
    sizes = {}
    for m, d in M.items():
        sizes.setdefault(d["L"], []).append(m)
    shift = {}
    for L, ms in sizes.items():
        kmax = int(round(0.2 * L)); cross, within = [], []
        for i in range(len(ms)):
            Ai = np.array([M[ms[i]]["D"][g] for g in G])
            b = per[ms[i]]["_boot"]
            for r in range(20):  # within-seed noise reference
                k, gain, m0 = shift_gain(b[2 * r], b[2 * r + 1], kmax); within.append((k, gain, m0))
            for j in range(i + 1, len(ms)):
                Aj = np.array([M[ms[j]]["D"][g] for g in G])
                k, gain, m0 = shift_gain(Ai, Aj, kmax)
                cross.append(dict(a=ms[i], b=ms[j], shift=k, gain=gain, mse0=m0))
        shift[str(L)] = dict(models=ms, kmax=kmax, cross=cross,
                             cross_mse0_median=float(np.median([c["mse0"] for c in cross])) if cross else None,
                             within_mse0_median=float(np.median([w[2] for w in within])),
                             cross_gain_median=float(np.median([c["gain"] for c in cross])) if cross else None,
                             within_gain_median=float(np.median([w[1] for w in within])),
                             cross_nonzero_shift_frac=float(np.mean([c["shift"] != 0 for c in cross])) if cross else None,
                             within_nonzero_shift_frac=float(np.mean([w[0] != 0 for w in within])))
    # behaviour profiles
    beh = {}
    for key in ["profile_eval", "profile_ood"]:
        frames = sorted(set.intersection(*[set(M[m][key]) for m in M]))
        cross, within = [], []
        ms = list(M)
        for f in frames:
            for i in range(len(ms)):
                for j in range(i + 1, len(ms)):
                    x, yx = flat_profile(M[ms[i]][key], f); y, yy = flat_profile(M[ms[j]][key], f)
                    if yx == yy:
                        cross.append(float(np.corrcoef(x, y)[0, 1]))
        for m in ms:
            for i in range(len(frames)):
                for j in range(i + 1, len(frames)):
                    x, yx = flat_profile(M[m][key], frames[i]); y, yy = flat_profile(M[m][key], frames[j])
                    common = sorted(set(yx) & set(yy), key=int)
                    if len(common) > 5:
                        px, py = M[m][key][frames[i]], M[m][key][frames[j]]
                        within.append(float(np.corrcoef([px[c] for c in common], [py[c] for c in common])[0, 1]))
        beh[key] = dict(frames=frames, cross_seed_r_median=float(np.median(cross)) if cross else None,
                        within_seed_crossframe_r_median=float(np.median(within)) if within else None,
                        n_cross=len(cross), n_within=len(within))
    # relation to H-089 read-out dependence
    rel = None
    if os.path.exists(a.h089):
        rows = {r["model"]: r for r in json.load(open(a.h089))["rows"]}
        common = [m for m in per if m in rows]
        if len(common) >= 4:
            from scipy.stats import spearmanr
            rel = dict(n=len(common),
                       rho_handover_dep=float(spearmanr([per[m]["handover"] for m in common], [rows[m]["readout_dep_d05"] for m in common])[0]),
                       rho_Rmid_dep=float(spearmanr([per[m]["R_mid"] for m in common], [rows[m]["readout_dep_d05"] for m in common])[0]))
    for m in per:
        per[m].pop("_boot")
    out = dict(per_model=per, depth_shift=shift, behaviour=beh, h089_relation=rel)
    json.dump(out, open(os.path.join(a.run, "score.json"), "w"), indent=1)
    for m, p in per.items():
        print(f"{m:16s} L={p['L']:2d} n={p['n_pairs']:2d} handover={p['handover']:.2f} {np.round(p['handover_ci'], 2)} "
              f"R_mid={p['R_mid']:.2f} {np.round(p['R_mid_ci'], 2)}")
    for L, s in shift.items():
        print(f"L={L}: mse0 cross {s['cross_mse0_median']} vs within {s['within_mse0_median']:.4f}; "
              f"gain cross {s['cross_gain_median']} vs within {s['within_gain_median']:.3f}; "
              f"nonzero shift cross {s['cross_nonzero_shift_frac']} vs within {s['within_nonzero_shift_frac']:.2f}")
    print("behaviour", json.dumps(beh)); print("h089", rel)


if __name__ == "__main__":
    main()
