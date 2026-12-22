"""T20: slope of log(speed-up) against log(output scale), output layer trainable vs frozen (paired by initialisation)."""
import json, glob, collections, numpy as np
T = collections.defaultdict(dict); CAP = 20000; rng = np.random.default_rng(0); S = [1, 2, 4, 8, 16]
for f in glob.glob("runs/T20_exponent/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; T[c["deg"], c["freeze_out"], c["out_scale"]][c["init_seed"]] = next((l["step"] for l in r["log"] if l["accA0"] >= 0.9), CAP)
for d in (2, 3):
    sl = {}
    for fr in (False, True):
        M = np.array([[T[d, fr, s][i] for s in S] for i in sorted(T[d, fr, 1])]); ok = (M < CAP).mean(0) == 1; x = np.log(S)[ok]
        sl[fr] = np.array([-np.polyfit(x, np.log(m[ok]), 1)[0] for m in M]); g = np.log(np.median(M[:, 0]) / np.median(M, 0))
        b = np.percentile(np.median(rng.choice(sl[fr], (10000, len(M))), 1), [2.5, 97.5])
        print(f"degree {d} output {'frozen   ' if fr else 'trainable'}: median T {np.median(M,0).astype(int).tolist()} capped {(M>=CAP).sum(0).tolist()} | slope over scales {[s for s, o in zip(S, ok) if o]}: {np.median(sl[fr]):.2f} [{b[0]:.2f},{b[1]:.2f}] | local slopes {np.round(-np.diff(np.log(np.median(M,0)))/np.log(2),2).tolist()}")
    v = sl[True] - sl[False]; b = np.percentile(np.median(rng.choice(v, (10000, len(v))), 1), [2.5, 97.5]); print(f"   frozen minus trainable {np.median(v):+.2f} [{b[0]:+.2f},{b[1]:+.2f}]")
