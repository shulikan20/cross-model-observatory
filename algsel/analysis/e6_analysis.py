"""Pre-registered E6 analysis (docs/04g_protocol_E6.md)."""
import json, glob, collections, math, numpy as np
def first(L, k, t=0.9): return next((l["step"] for l in L if l.get(k, -1) >= t), float("inf"))
def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
D = collections.defaultdict(dict)
for f in glob.glob("runs/E6_reversal/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; D[(c["opt"], c["width"], c["init_seed"])][c["cond"]] = r["log"]
verdict = {}
for g in [("sgd", 128), ("sgd", 512), ("adam", 128), ("adam", 512)]:
    rows = [D[k] for k in D if k[:2] == g and len(D[k]) == 3]
    fasterL = [first(d["B"], "accB") < first(d["A"], "accA0") for d in rows]
    pref = [d["mixed"][-1]["prefA"] for d in rows]
    dec = [(p, fl) for p, fl in zip(pref, fasterL) if not (0.25 < p < 0.75)]
    correct = sum((p < 0.25) == fl for p, fl in dec); n = len(dec); lo, hi = wilson(correct, n)
    pre = np.mean(fasterL) >= 0.8
    ok = (not pre) and None or ((lo > 0.6 and correct / max(n, 1) >= 0.8) if g[0] == "adam" else (hi < 0.5))
    verdict[g] = (pre, ok, lo, hi)
    print(f"{g}: n={len(rows)} L faster in isolation {np.mean(fasterL):.2f} (precondition {'ok' if pre else 'FAILED'}) | decided {n}, coexist {len(rows)-n} | "
          f"race-winner accuracy {correct}/{n} = {correct/max(n,1):.2f} Wilson [{lo:.2f},{hi:.2f}] | parity adopted {np.mean(np.array(pref) > 0.75):.2f} | prediction met: {ok}")
interp = {g: v for g, v in verdict.items() if v[0]}
fals = all(verdict[g][2] > 0.5 for g in [("sgd", 128), ("sgd", 512)] if verdict[g][0])
print("OVERALL:", "falsified" if fals else "supported" if interp and all(v[1] for v in interp.values()) else "partial")
