"""E4 (H-096 proper test): does a donor-free susceptibility index of the recipient predict the strongest baseline?

Usage: python3 experiments/p2_e4_score.py RUN_DIR [RUN_DIR ...]   (writes runs/p2-e4-score.json)

Unit = (run, recipient B): one code rule and one recipient. Used rows (Mc - Mf >= min_gap) are split by their
order in the file: odd positions -> index half, even positions -> outcome half (disjoint items).
  S_srand    = index half: mean over rows of mean_j |E(srand_j, alpha 1)|  (directions from B's own state distribution)
  S_ownother = index half: mean |E(ownother, alpha 1)|                     (B's own other-rule code)
  Y          = outcome half: for each trained donor A, max over cell means of {other:A, shuf:A, randinit(A's arch)},
               then mean over donors; the strongest baseline per cell (signed E, alpha 1)
  Ycode      = outcome half: mean over trained donors of the cell mean of code:A (secondary)
Eligible: >= 6 used rows in each half and own E (all used rows) >= 0.3.
Primary: Spearman rho(S_srand, Y) over eligible units. (a) supported rho >= 0.5; falsified rho < 0.2.
"""
import json, os, sys, glob
import numpy as np
from scipy.stats import spearmanr

ALPHA = "1"


def unit(rows):
    U = [r for r in rows if r.get("used")]
    idx, out = U[1::2], U[0::2]
    if not U:
        return None
    keys = {k for r in U for k in r if k.startswith("code:")}
    trained = sorted({k for k in keys if not k.split(":", 1)[1].startswith("rand") and k.endswith(f"|{ALPHA}")})
    m = lambda R, k: float(np.mean([r[k] for r in R if k in r])) if any(k in r for r in R) else np.nan  # noqa: E731
    own = m(U, f"own|{ALPHA}")
    s_srand = float(np.mean([np.mean([abs(r[f"srand{j}|{ALPHA}"]) for j in range(3)]) for r in idx])) if idx and f"srand0|{ALPHA}" in idx[0] else np.nan
    s_oo = float(np.mean([abs(r[f"ownother|{ALPHA}"]) for r in idx])) if idx and f"ownother|{ALPHA}" in idx[0] else np.nan
    Y, Yc, per = [], [], {}
    for k in trained:
        A, la = k.split(":", 1)[1].rsplit("|", 2)[:2]
        arch = A
        rk = sorted({q for q in keys if q.split(":", 1)[1].startswith("rand") and q.split(":", 1)[1].split("|")[0].split(":", 1)[1] == arch
                     and q.endswith(f"|{ALPHA}")})
        b = {"other": m(out, f"other:{A}|{la}|{ALPHA}"), "shuf": m(out, f"shuf:{A}|{la}|{ALPHA}"),
             "randinit": float(np.nanmean([m(out, q) for q in rk])) if rk else np.nan}
        Y.append(np.nanmax(list(b.values()))); Yc.append(m(out, k)); per[A] = dict(b, code=m(out, k))
    return dict(n_idx=len(idx), n_out=len(out), own=own, S_srand=s_srand, S_ownother=s_oo,
                Y=float(np.mean(Y)) if Y else np.nan, Ycode=float(np.mean(Yc)) if Yc else np.nan, donors=per)


def main():
    units = {}
    for run in sys.argv[1:]:
        for p in sorted(glob.glob(os.path.join(run, "B_*.json"))):
            d = json.load(open(p)); u = unit(d["rows"])
            if u:
                units[f"{os.path.basename(run.rstrip('/'))}|{d['B']}"] = u
    for k, u in units.items():
        u["eligible"] = bool(u["n_idx"] >= 6 and u["n_out"] >= 6 and u["own"] >= 0.3 and np.isfinite(u["S_srand"]) and np.isfinite(u["Y"]))
    el = [k for k, u in units.items() if u["eligible"]]
    res = dict(units=units, eligible=el, n=len(el))
    if len(el) >= 4:
        S = np.array([units[k]["S_srand"] for k in el]); Y = np.array([units[k]["Y"] for k in el])
        O = np.array([units[k]["S_ownother"] for k in el]); C = np.array([units[k]["Ycode"] for k in el])
        rng = np.random.default_rng(0); bs = []
        for _ in range(2000):
            i = rng.integers(0, len(el), len(el))
            if len(set(i)) > 2:
                bs.append(spearmanr(S[i], Y[i])[0])
        rho = float(spearmanr(S, Y)[0])
        res.update(rho_srand_Y=rho, rho_ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                   p_srand_Y=float(spearmanr(S, Y)[1]),
                   rho_ownother_Y=float(spearmanr(O, Y)[0]) if np.all(np.isfinite(O)) else None,
                   rho_srand_Ycode=float(spearmanr(S, C)[0]),
                   reading="(a) supported" if rho >= 0.5 else "(a) falsified" if rho < 0.2 else "undetermined (0.2-0.5)")
    json.dump(res, open(os.path.join("runs", "p2-e4-score.json"), "w"), indent=1)
    for k, u in units.items():
        print(f"{k:34s} el={u['eligible']!s:5s} n={u['n_idx']}/{u['n_out']} own={u['own']:.2f} S_srand={u['S_srand']:.3f} "
              f"S_oo={u['S_ownother']:.3f} Y={u['Y']:.3f} Ycode={u['Ycode']:.3f}")
    print({k: v for k, v in res.items() if k not in ("units",)})


if __name__ == "__main__":
    main()
