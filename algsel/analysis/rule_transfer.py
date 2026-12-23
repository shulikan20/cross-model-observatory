"""Rule B unchanged (E12) on a new grid. Usage: rule_transfer.py RUN[,RUN2] ; reads runs/<RUN>_extract.json.
Arms may have different numbers of seeds; F is the median paired log(T_alone/T_mixed)."""
import json, sys, collections, numpy as np
TK = sys.argv[2] if len(sys.argv) > 2 else "T"   # T, or T2 for the second threshold
CAPS = {"default": 20000}; D = collections.defaultdict(dict); G = []
for R in sys.argv[1].split(","):
    cap = json.load(open(f"configs/{R}.json"))["base"]["steps"]
    for o in json.load(open(f"runs/{R}_extract.json")):
        k = (o.get("grp", R), o["cue"]); G.append(k); D[k + (o["arm"],)][o["seed"]] = o; CAPS[k] = o.get("cap", cap) if o["arm"] == "A" else CAPS.get(k, cap)
rng = np.random.default_rng(0); rows = []
def clock(q, step, T, CAP):
    I = np.concatenate([[0], np.cumsum(np.maximum(q[:-1], 0) * np.diff(step))])
    if I[-1] >= T: return np.interp(T, I, step)
    ql = np.mean(np.maximum(q[-10:], 0)); return min(CAP, step[-1] + (T - I[-1]) / ql) if ql > 0 else CAP
for k in dict.fromkeys(G):
    CAP = CAPS[k]; t = lambda o: o[TK] or CAP; A, Rr = D[k + ("A",)], D[k + ("R",)]; TA = np.median([t(o) for o in A.values()])
    med = lambda arm, key: np.median([o[key] for o in D[k + (arm,)].values()], 0)
    sr = np.array(next(iter(Rr.values()))["step"]); pre = sr <= max(1500, sr[5]); K0, Ko0 = (np.mean(np.maximum(med("R", z), 0)[pre]) for z in ("K_hid", "K_out")); frozen = Ko0 == 0; Ko0 = Ko0 or 1.0
    for l in sorted(a[5:] for a in (x[-1] for x in list(D) if x[:2] == k) if a.startswith("mixed")):
        M = D[k + ("mixed" + l,)]; S = sorted(set(A) & set(M)); v = np.array([np.log(t(A[s]) / t(M[s])) for s in S]); b = np.percentile(np.median(rng.choice(v, (10000, len(v))), 1), [2.5, 97.5])
        cu = "cue" + l; st = np.array(next(iter(D[k + (cu,)].values()))["step"]); r, K, KO = (np.maximum(med(cu, z), 0) for z in ("r", "K_hid", "K_out")); KO = np.ones_like(K) if frozen else KO
        P = {n: np.log(TA / clock(q, st, TA, CAP)) for n, q in {"B": r * (K / K0 * KO / Ko0) ** .25, "Bhid": r * (K / K0) ** .25, "Bhalf": r * (K / K0) ** .5, "r only": r}.items()}
        kr = (np.maximum(med("R", "K_hid"), 0) * (np.ones(len(sr)) if frozen else np.maximum(med("R", "K_out"), 0))) ** .25   # baseline responsiveness as it changes during a run that learns nothing
        tail = kr[-10:].mean(); need = np.interp(TA, sr, np.concatenate([[0], np.cumsum(kr[:-1] * np.diff(sr))])) + max(0, TA - sr[-1]) * tail
        P["Bt"] = np.log(TA / clock(r * (K * KO) ** .25, st, need, CAP))
        ratio = np.median([o["TB"] or CAP for o in D[k + (cu,)].values()]) / TA; P["C"] = np.log(ratio / .12); m = min(len(st) - 1, int(np.searchsorted(st, TA / 2)))
        rows.append(dict(k=k, l=l, F=np.median(v), b=b, dec=b[0] > 0 or b[1] < 0, cap=np.median([t(o) for o in M.values()]) >= CAP, P=P, n=len(S)))
        w = rows[-1]; print(f"{k[0][-18:]:18s} {k[1]:9s} {l:4s} TA {TA:6.0f} | F {w['F']:+.2f} [{b[0]:+.2f},{b[1]:+.2f}]{'*' if w['dec'] else ' '}{'capped' if w['cap'] else '      '} | B {P['B']:+.2f} Bt {P['Bt']:+.2f} Bhid {P['Bhid']:+.2f} Bhalf {P['Bhalf']:+.2f} r {P['r only']:+.2f} | ratio {ratio:.3f} | mid: r {r[m]:.2f} Khid x{K[m]/K0:.1f} Kout x{KO[m]/Ko0:.1f}")
rk = lambda v: np.argsort(np.argsort(v))
for g in list(dict.fromkeys(w["k"][0] for w in rows)) + ["ALL"]:
    W = [w for w in rows if g == "ALL" or w["k"][0] == g]; d = [w for w in W if w["dec"]]; u = [w for w in W if not w["cap"]]
    print(f"-- {g}: decisive {len(d)} ({sum(w['F'] > 0 for w in d)} help)")
    for n in ("B", "Bt", "Bhid", "Bhalf", "r only", "C"):
        p, F = np.array([w["P"][n] for w in u]), np.array([w["F"] for w in u])
        print(f"   {n:7s} sign {sum(np.sign(w['P'][n]) == np.sign(w['F']) for w in d)}/{len(d)}  spearman {np.corrcoef(rk(p), rk(F))[0,1]:+.2f}" + (f"  median |err| {np.median(abs(p - F)):.2f} (bias {np.median(p - F):+.2f})" if n != "C" else ""))
