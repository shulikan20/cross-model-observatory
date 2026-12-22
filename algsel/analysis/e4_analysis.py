"""Pre-registered E4 analysis (docs/04e_protocol_E4.md)."""
import json, glob, collections, numpy as np
B = 20000
def first(log, key, thr=0.9):
    for l in log:
        if l[key] >= thr: return l["step"]
    return B
idx = collections.defaultdict(dict)
for f in glob.glob("runs/E4_optimizer/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]
    idx[(c["opt"], c["width"], c["init_seed"])][c["cond"] + ("_s8" if c.get("out_scale") else "")] = r["log"]
def boot(x):
    rng = np.random.default_rng(0); x = np.array(x); bs = [np.median(rng.choice(x, len(x))) for _ in range(10000)]
    return float(np.median(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
ok = []; fals = False; res = {}
for opt in ("sgd", "adam"):
    for w in (128, 512):
        F, S = [], []
        for k in sorted(k for k in idx if k[:2] == (opt, w)):
            d = idx[k]; ta = first(d["A"], "accA0")
            F.append(np.log(ta / first(d["mixed"], "accA0"))); S.append(np.log(ta / first(d["A_s8"], "accA0")))
        f, s = boot(F), boot(S); res[f"{opt}_{w}"] = dict(F=f, S=s, n=len(F))
        if opt == "sgd":
            c1, c2 = f[1] > np.log(1.25), s[1] > np.log(2); fals |= f[2] < 0
        else:
            c1, c2 = f[2] < 0, s[2] < np.log(1.25); fals |= f[1] > 0
        ok += [c1, c2]
        print(f"{opt:4s} w{w}: n={len(F)}  F (log T_iso/T_mix) {f[0]:+.3f} [{f[1]:+.3f},{f[2]:+.3f}] (x{np.exp(f[0]):.2f}) crit={c1} | "
              f"S (log scale-8 speed-up) {s[0]:+.3f} [{s[1]:+.3f},{s[2]:+.3f}] (x{np.exp(s[0]):.2f}) crit={c2}")
print("OVERALL:", "falsified" if fals else "supported" if all(ok) else "partial", f"({sum(ok)}/8 criteria)")
json.dump(res, open("runs/E4_results.json", "w"), indent=1)
