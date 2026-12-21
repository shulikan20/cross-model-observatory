"""Pre-registered E3 analysis (docs/04d_protocol_E3.md)."""
import json, glob, collections, numpy as np
B = 20000; INF = float("inf")
def first(log, key, thr=0.9):
    for l in log:
        if l[key] >= thr: return l["step"]
    return INF
# calibration from P5 out_scale arm
cal = collections.defaultdict(lambda: collections.defaultdict(list))
for f in glob.glob("runs/P5_scale_mechanism/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]
    if c.get("pre") or c.get("reset_after_pre"): continue
    cal[c["width"]][c.get("out_scale", 1)].append(first(r["log"], "accA0"))
G = {}
for w, d in cal.items():
    S = sorted(d); base = np.median(d[1])
    G[w] = (np.log(S), np.log([base / np.median(d[s]) for s in S]))
    print(f"calibration width {w}: " + ", ".join(f"s={s}: g={base/np.median(d[s]):.2f}" for s in S))
def g(w, rho):
    ls, lg = G[w]; return float(np.exp(np.interp(np.log(max(rho, 1e-9)), ls, lg)))   # np.interp clamps at ends
def clock(log, target, w=None):
    I = 0.0; a0 = log[0]["a_norm"]
    for a, b in zip(log[:-1], log[1:]):
        I += 2 * a["cB"] * (g(w, a["a_norm"] / a0) if w else 1.0) * (b["step"] - a["step"])
        if I >= target: return b["step"]
    return INF
def boot(x, nb=10000):
    rng = np.random.default_rng(0); x = np.array(x)
    bs = [np.median(rng.choice(x, len(x))) for _ in range(nb)]
    return float(np.median(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
def R(obs, pred):
    if not np.isfinite(obs) and not np.isfinite(pred): return None
    return float(np.log((obs if np.isfinite(obs) else B) / (pred if np.isfinite(pred) else B)))
idx = collections.defaultdict(dict)
for f in glob.glob("runs/E3_scaleclock/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]
    idx[(c["arch"], c["width"], c["lin"]["alpha"], c["init_seed"])][c["cond"]] = r["log"]
out = {}; verdicts = {}
for cell in sorted({k[:3] for k in idx}):
    Rs, Rp, und = [], [], 0
    for k in sorted(k for k in idx if k[:3] == cell):
        d = idx[k]
        if len(d) < 3: continue
        TP = first(d["A"], "accA0"); obs = first(d["mixed"], "accA0")
        ts = clock(d["B"], TP, 128 if cell[0] == "twotower" else cell[1]) if np.isfinite(TP) else INF
        tp = clock(d["B"], TP) if np.isfinite(TP) else INF
        rs = R(obs, ts); rp = R(obs, tp)
        if rs is None: und += 1
        else: Rs.append(rs)
        if rp is not None: Rp.append(rp)
    n = len(Rs) + und; ms = boot(Rs); mp = boot(Rp) if Rp else (np.nan,) * 3
    v = "uninterpretable" if und > 0.3 * n else "inside" if (ms[1] >= -0.25 and ms[2] <= 0.25) else "outside" if (ms[2] < -0.25 or ms[1] > 0.25) else "straddles"
    verdicts[cell] = v; out[str(cell)] = dict(n=n, undefined=und, R_scale=ms, R_plain=mp, verdict=v)
    print(f"{cell}: n={n} undef={und} | R_scale {ms[0]:+.3f} [{ms[1]:+.3f},{ms[2]:+.3f}] -> {v} | R_plain {mp[0]:+.3f} [{mp[1]:+.3f},{mp[2]:+.3f}]")
ctrl = [v for c, v in verdicts.items() if c[0] == "twotower"]; mlp = [v for c, v in verdicts.items() if c[0] == "mlp"]
ok = all(v == "inside" for v in ctrl)
print("OVERALL:", "CONTROL FAILED" if not ok else "H5-quant supported" if mlp.count("inside") >= 3 else
      "H5-quant falsified" if mlp.count("outside") >= 2 else "partial", f"(MLP verdicts {mlp}, control {ctrl})")
json.dump(out, open("runs/E3_results.json", "w"), indent=1)
