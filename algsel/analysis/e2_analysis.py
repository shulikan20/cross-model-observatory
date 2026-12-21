"""Pre-registered E2 analysis (docs/04c_protocol_E2.md)."""
import json, glob, collections, numpy as np
B = 20000; INF = float("inf")
def first(log, key, thr=0.9):
    for l in log:
        if l[key] >= thr: return l["step"]
    return INF
def clock(log, target):
    I = 0.0
    for a, b in zip(log[:-1], log[1:]):
        I += 2 * a["cB"] * (b["step"] - a["step"])
        if I >= target: return b["step"]
    return INF
def boot_median(x, inits, seed=0, nb=10000):
    rng = np.random.default_rng(seed); x = np.array(x); idx = np.arange(len(x))
    bs = [np.median(x[rng.choice(idx, len(idx))]) for _ in range(nb)]
    return float(np.median(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
idx = collections.defaultdict(dict)
for f in glob.glob("runs/E2_main/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]
    idx[(c["arch"], c["width"], c["lin"]["alpha"], c["init_seed"])][c["cond"]] = r["log"]
cells = sorted({k[:3] for k in idx}); out = {}
for cell in cells:
    R, undef, prefs, rows = [], 0, [], []
    for k in sorted(k for k in idx if k[:3] == cell):
        d = idx[k]
        if len(d) < 3: continue
        TP = first(d["A"], "accA0"); obs = first(d["mixed"], "accA0")
        That = clock(d["B"], TP) if np.isfinite(TP) else INF
        prefs.append(d["mixed"][-1]["prefA"])
        if not np.isfinite(obs) and not np.isfinite(That): undef += 1; rows.append((k[3], TP, obs, That, None)); continue
        o = obs if np.isfinite(obs) else B; t = That if np.isfinite(That) else B
        R.append(np.log(o / t)); rows.append((k[3], TP, obs, That, R[-1]))
    n = len(R) + undef
    m = boot_median(R, None) if R else (np.nan,) * 3
    v = "H1-e" if (m[1] >= -0.25 and m[2] <= 0.25) else "H2-fac" if m[2] < -0.25 else "H2-comp" if m[1] > 0.25 else "inconclusive"
    coex = float(np.mean([(0.25 < p < 0.75) for p in prefs]))
    out[str(cell)] = dict(n=n, undefined=undef, median_R=m, verdict=v, coexist=coex, mean_prefA=float(np.mean(prefs)), rows=rows)
    print(f"{cell}: n={n} undefined={undef} median R {m[0]:.3f} [{m[1]:.3f}, {m[2]:.3f}] -> {v} | mean prefA {np.mean(prefs):.2f} coexist {coex:.2f}"
          + ("  (UNINTERPRETABLE: >30% undefined)" if undef > 0.3 * n else ""))
ctrl = [out[str(c)] for c in cells if c[0] == "twotower"]; mlp = [out[str(c)] for c in cells if c[0] == "mlp"]
ok = all(c["verdict"] == "H1-e" for c in ctrl)
nf = sum(c["verdict"] == "H2-fac" for c in mlp); nh = sum(c["verdict"] == "H1-e" for c in mlp)
print("OVERALL:", "CLOCK CONTROL FAILED" if not ok else "H1-e falsified in shared-unit MLPs (facilitation)" if nf >= 3
      else "H1-e supported" if nh >= 3 else "mixed/inconclusive", f"(control ok={ok}, fac {nf}/4, H1-e {nh}/4)")
json.dump(out, open("runs/E2_results.json", "w"), indent=1, default=float)
