"""Blind prediction of T27 from T29. 'predict' reads only T27's no-cue arm; 'score' compares with the cue arms afterwards."""
import json, glob, sys, collections, numpy as np
CAP = 10000; LAM = ["0.6", "0.7", "0.8", "0.9", "0.95", "1.0"]
def times(arms):
    D = collections.defaultdict(dict)
    for f in glob.glob("runs/T27_reliability/raw/*.json"):
        r = json.load(open(f)); c = r["cfg"]
        if c["arm"] in arms: D[c["arm"]][c["init_seed"]] = next((l["step"] for l in r["log"] if l["accA0"] >= .9), CAP)
    return D
def solve(q, st, need):
    I = np.concatenate([[0], np.cumsum(q[:-1] * np.diff(st))])
    return np.interp(need, I, st) if I[-1] >= need else min(CAP, st[-1] + (need - I[-1]) / max(q[-10:].mean(), 1e-12))
if sys.argv[1] == "predict":
    TA = np.median(list(times({"nocue"})["nocue"].values())); X = [json.load(open(f)) for f in glob.glob("runs/T29_blind/raw/*.json")]
    def med(a, k): return np.maximum(np.median([[p[k] for p in r["pdiag"]] for r in X if r["cfg"]["arm"] == a], 0), 0)
    st = np.array([p["step"] for p in X[0]["pdiag"]]); KR, KO = med("R", "K_hid"), med("R", "K_out"); b = (KR * KO) ** .25; pre = st <= max(1500, st[5]); b0 = (KR[pre].mean() * KO[pre].mean()) ** .25
    need = np.interp(TA, st, np.concatenate([[0], np.cumsum(b[:-1] * np.diff(st))])) + max(0, TA - st[-1]) * b[-10:].mean(); P = {}
    for l in LAM:
        r, k = med("cue" + l, "r"), (med("cue" + l, "K_hid") * med("cue" + l, "K_out")) ** .25
        P[l] = {"Bt": np.log(TA / solve(r * k, st, need)), "B": np.log(TA / solve(r * k / b0, st, TA)), "r": np.log(TA / solve(r, st, TA))}; print(l, {n: round(v, 2) for n, v in P[l].items()})
    json.dump({"TA": TA, "pred": P}, open("runs/T29_predictions.json", "w"), indent=1)
else:
    P = json.load(open("runs/T29_predictions.json"))["pred"]; D = times({"nocue"} | {"mixed" + l for l in LAM}); S = sorted(D["nocue"]); rng = np.random.default_rng(0); F = {}
    for l in LAM:
        v = np.array([np.log(D["nocue"][s] / D["mixed" + l][s]) for s in S]); b = np.percentile(np.median(rng.choice(v, (10000, len(v))), 1), [2.5, 97.5]); F[l] = np.median(v)
        print(f"{l:5s} observed {F[l]:+.2f} [{b[0]:+.2f}, {b[1]:+.2f}] | " + " ".join(f"{n} {v:+.2f}" for n, v in P[l].items()))
    rk = lambda v: np.argsort(np.argsort(v)); o = np.array([F[l] for l in LAM])
    for n in ("Bt", "B", "r"): p = np.array([P[l][n] for l in LAM]); print(f"{n:3s} spearman {np.corrcoef(rk(p), rk(o))[0,1]:+.2f} median |err| {np.median(abs(p - o)):.2f}")
