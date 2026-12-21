"""Pre-registered E1b analysis (docs/04b_protocol_E1b.md). Differences from E1:
 (1) crossing times are linearly interpolated between evaluations (removes grid ties);
 (2) H1-a primary criterion is a difference-in-differences against the two-tower control:
     D(w) = [paired - ceiling]_MLP(w) - [paired - ceiling]_twotower, CI lower bound > -0.10,
     plus paired - base > 0; the control must itself show paired - base > 0 and H1-b within +-0.15.
 Everything else (adoption thresholds, ceiling, shuffled control, bootstrap) as in E1."""
import json, glob, collections, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import e1_analysis as E
def Ti(log, key, thr=0.9):
    prev = None
    for l in log:
        if l[key] >= thr:
            if prev is None or l[key] == prev[key]: return float(l["step"])
            return prev["step"] + (thr - prev[key]) / (l[key] - prev[key]) * (l["step"] - prev["step"])
        prev = l
    return float("inf")
E.T = Ti   # interpolated crossing times everywhere
def did(rows_m, rows_c, inits):
    bym, byc = collections.defaultdict(list), collections.defaultdict(list)
    for r in rows_m: bym[r["init"]].append(r)
    for r in rows_c: byc[r["init"]].append(r)
    def gap(R):
        D = [r for r in R if r["w"] in "AB"]; return np.mean([r["paired"] for r in D]) - np.mean([r["ceil"] for r in D])
    est = gap(rows_m) - gap(rows_c); bs = []
    rng = np.random.default_rng(1)
    for _ in range(E.NB):
        s = rng.choice(inits, len(inits))
        bs.append(gap([r for i in s for r in bym[i]]) - gap([r for i in s for r in byc[i]]))
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
if __name__ == "__main__":
    idx = E.load("E1b_main"); idx.update(E.load("E1b_control"))
    res = {w: E.report(idx, "mlp", w) for w in (32, 128, 512)}; ctrl = E.report(idx, "twotower", 128)
    rc, inits = E.analyse(idx, "twotower", 128)
    f = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    print("CONTROL twotower:", "paired", f(ctrl["paired"]), "ceil", f(ctrl["ceil"]), "p-c", f(ctrl["paired_minus_ceil"]),
          "p-base", f(ctrl["paired_minus_base"]), "logratio", f(ctrl["median_logratio"]), "coexist", f(ctrl["coexist_rate"]))
    ctrl_ok = ctrl["paired_minus_base"][1] > 0 and ctrl["verdict"]["H1b"] == "H1"
    npass = nfail = nb = nbf = 0; out = {"control": ctrl}
    for w, o in res.items():
        rm, _ = E.analyse(idx, "mlp", w); D = did(rm, rc, inits)
        a = D[1] > -0.10 and o["paired_minus_base"][1] > 0
        npass += a; nfail += D[2] < -0.10 or False
        nb += o["verdict"]["H1b"] == "H1"; nbf += o["verdict"]["H1b"] in ("H2-fac", "H2-comp")
        print(f"MLP w{w}: paired {f(o['paired'])} ceil {f(o['ceil'])} base {f(o['base'])} shuf {f(o['shuf'])} | p-c {f(o['paired_minus_ceil'])} "
              f"| DiD {f(D)} | p-base {f(o['paired_minus_base'])} | logratio {f(o['median_logratio'])} -> {o['verdict']['H1b']} | coexist {f(o['coexist_rate'])} | H1a'={a}")
        o["DiD"] = D; o["H1a_prime"] = bool(a); out[w] = o
    overall = ("CONTROL FAILED" if not ctrl_ok else "H1 supported" if (npass >= 2 and nb >= 2)
               else "H1 falsified" if (nbf >= 2 or (3 - npass) >= 2) else "inconclusive")
    print("OVERALL:", overall, f"(H1a' {npass}/3, H1b within {nb}/3, control ok={ctrl_ok})")
    json.dump(out, open("runs/E1b_results.json", "w"), indent=1, default=float)
