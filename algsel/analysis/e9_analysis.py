"""Pre-registered E9 analysis (docs/04j_protocol_E9.md). With 'times' prints per-run times (to merge the two machines);
otherwise reads runs/E9_times_*.json."""
import json, glob, sys, numpy as np
from math import comb
CAP = 10000
if len(sys.argv) > 2 and sys.argv[1] == "times":
    out = {}
    for f in glob.glob(f"runs/{sys.argv[2]}/raw/*.json"):
        r = json.load(open(f)); c = r["cfg"]; out[f"{c['arm']}_{c['init_seed']}"] = next((l["step"] for l in r["log"] if l["accA0"] >= 0.9), CAP)
    print(json.dumps(dict(sorted(out.items())))); sys.exit()
T = {}
for f in glob.glob("runs/E9_times_*.json"): T.update(json.load(open(f)))
S = range(10000, 10160); miss = [s for s in S if f"A_{s}" not in T or f"mixed_{s}" not in T]
assert not miss, f"incomplete: {len(miss)} pairs missing"
def rep(S, tag):
    rng = np.random.default_rng(0); a = np.array([T[f"A_{s}"] for s in S]); m = np.array([T[f"mixed_{s}"] for s in S]); F = np.log(a / m)
    b = np.median(rng.choice(F, (10000, len(F))), 1); lo, hi = np.percentile(b, [2.5, 97.5])
    print(f"{tag}: n={len(F)} median T alone {np.median(a):.0f} mixed {np.median(m):.0f} | F {np.median(F):+.3f} [{lo:+.3f},{hi:+.3f}] = x{np.exp(np.median(F)):.2f}"); return a, m, lo, hi
a, m, lo, hi = rep(S, "all"); rep(range(10000, 10120), "  Mac"); rep(range(10120, 10160), "  container")
print("PRIMARY:", "FACILITATION" if lo > 0 else "COMPETITION" if hi < 0 else "NO MLP-SIZED FACILITATION" if hi < np.log(1.25) else "INCONCLUSIVE")
x = int(((m == CAP) & (a < CAP)).sum()); y = int(((a == CAP) & (m < CAP)).sum()); n = x + y
p = sum(comb(n, k) for k in range(x, n + 1)) / 2 ** n if n else 1.0
print(f"SECONDARY: unreached mixed {(m==CAP).sum()} alone {(a==CAP).sum()} of {len(a)}; discordant {x} vs {y}, one-sided p = {p:.2g} -> {'supported' if p < 0.01 else 'not supported'}")
