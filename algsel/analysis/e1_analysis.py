"""Pre-registered E1 analysis (docs/04_protocol_E1.md). Do not change definitions after E1 data exist."""
import json, glob, collections, sys, numpy as np
BIG = float("inf"); RNG = np.random.default_rng(0); NB = 10000

def T(log, key, thr=0.9):
    for l in log:
        if l[key] >= thr: return l["step"]
    return BIG

def load(name):
    idx = collections.defaultdict(dict)
    for f in glob.glob(f"runs/{name}/raw/*.json"):
        r = json.load(open(f)); c = r["cfg"]; L = r["log"]
        idx[(c.get("arch", "mlp"), c["width"], c["init_seed"], c["data_seed"])][c["cond"]] = \
            dict(TA=T(L, "accA"), TB=T(L, "accB"), TM=T(L, "accM"), pref=L[-1]["prefA"])
    return idx

def adopted(p): return "A" if p > 0.75 else ("B" if p < 0.25 else "C")
def pred(a, b): return "tie" if a == b else ("A" if a < b else "B")
def score(p, w): return 0.5 if p == "tie" else float(p == w)

def analyse(idx, arch, width):
    keys = sorted(k for k in idx if k[0] == arch and k[1] == width and all(c in idx[k] for c in ("A", "B", "mixed")))
    inits = sorted({k[2] for k in keys}); datas = sorted({k[3] for k in keys})
    rows = []
    for i in inits:
        isoA = {s: idx[(arch, width, i, s)]["A"]["TA"] for s in datas if (arch, width, i, s) in idx}
        isoB = {s: idx[(arch, width, i, s)]["B"]["TB"] for s in datas if (arch, width, i, s) in idx}
        W = {s: adopted(idx[(arch, width, i, s)]["mixed"]["pref"]) for s in datas}
        mA, mB = np.median(list(isoA.values())), np.median(list(isoB.values()))
        j = inits[(inits.index(i) + 1) % len(inits)]
        for s in datas:
            m = idx[(arch, width, i, s)]["mixed"]; w = W[s]
            others = [W[t] for t in datas if t != s and W[t] in "AB"]
            ce = 0.5 if (not others or others.count("A") == others.count("B")) else float(max(set(others), key=others.count) == w)
            sh = idx[(arch, width, j, s)]
            rows.append(dict(init=i, w=w, paired=score(pred(isoA[s], isoB[s]), w), initlvl=score(pred(mA, mB), w),
                             ceil=ce, shuf=score(pred(sh["A"]["TA"], sh["B"]["TB"]), w),
                             lr=np.log(m["TM"] / min(isoA[s], isoB[s])) if np.isfinite(m["TM"]) and np.isfinite(min(isoA[s], isoB[s])) else np.nan,
                             gap=abs(np.log(isoA[s] / isoB[s])) if np.isfinite(isoA[s]) and np.isfinite(isoB[s]) else np.inf,
                             cens=(not np.isfinite(isoA[s])) + (not np.isfinite(isoB[s]))))
    return rows, inits

def boot(rows, inits, fn):
    by = collections.defaultdict(list)
    for r in rows: by[r["init"]].append(r)
    est = fn(rows); bs = []
    for _ in range(NB):
        smp = [r for i in RNG.choice(inits, len(inits)) for r in by[i]]
        bs.append(fn(smp))
    bs = np.array(bs, float); bs = bs[np.isfinite(bs)]
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)

def report(idx, arch, width):
    rows, inits = analyse(idx, arch, width)
    dec = [r for r in rows if r["w"] in "AB"]
    base = lambda R: max(sum(r["w"] == "A" for r in R), sum(r["w"] == "B" for r in R)) / max(1, len(R))
    acc = lambda k: (lambda R: np.mean([r[k] for r in R]) if R else np.nan)
    out = {"arch": arch, "width": width, "n_inits": len(inits), "n_mixed": len(rows), "n_decided": len(dec),
           "censored_iso_frac": sum(r["cens"] for r in rows) / (2 * len(rows))}
    D = lambda R: [r for r in R if r["w"] in "AB"]
    for k in ("paired", "initlvl", "ceil", "shuf"): out[k] = boot(rows, inits, lambda R, k=k: acc(k)(D(R)))
    out["base"] = boot(rows, inits, lambda R: base(D(R)))
    out["paired_minus_ceil"] = boot(rows, inits, lambda R: acc("paired")(D(R)) - acc("ceil")(D(R)))
    out["paired_minus_base"] = boot(rows, inits, lambda R: acc("paired")(D(R)) - base(D(R)))
    out["paired_minus_shuf"] = boot(rows, inits, lambda R: acc("paired")(D(R)) - acc("shuf")(D(R)))
    out["median_logratio"] = boot(rows, inits, lambda R: np.nanmedian([r["lr"] for r in D(R)]) if D(R) else np.nan)
    out["coexist_rate"] = boot(rows, inits, lambda R: np.mean([r["w"] == "C" for r in R]))
    close = [r for r in dec if r["gap"] < 0.1]; far = [r for r in dec if r["gap"] >= 0.1]
    out["close"] = dict(n=len(close), paired=acc("paired")(close), ceil=acc("ceil")(close), lr=float(np.nanmedian([r["lr"] for r in close])) if close else None)
    out["far"] = dict(n=len(far), paired=acc("paired")(far), ceil=acc("ceil")(far), lr=float(np.nanmedian([r["lr"] for r in far])) if far else None)
    a = out["paired_minus_ceil"][1] > -0.10 and out["paired_minus_base"][1] > 0
    lo, hi = out["median_logratio"][1:]
    b = "H1" if (lo >= -0.15 and hi <= 0.15) else ("H2-fac" if hi < -0.15 else ("H2-comp" if lo > 0.15 else "inconclusive"))
    out["verdict"] = dict(H1a=a, H1b=b, H1c=out["coexist_rate"][0] < 0.05)
    return out

if __name__ == "__main__":
    idx = load("E1_main"); idx.update(load("E1_control"))
    res = [report(idx, "mlp", w) for w in (32, 128, 512)] + [report(idx, "twotower", 128)]
    def f(t): return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]" if isinstance(t, tuple) else t
    for o in res:
        print(f"\n== {o['arch']} width {o['width']}: inits {o['n_inits']}, mixed {o['n_mixed']}, decided {o['n_decided']}, censored iso {o['censored_iso_frac']:.3f}")
        for k in ("paired", "initlvl", "ceil", "base", "shuf", "paired_minus_ceil", "paired_minus_base", "paired_minus_shuf", "median_logratio", "coexist_rate"):
            print(f"  {k:18s} {f(o[k])}")
        print("  close", o["close"], "\n  far  ", o["far"], "\n  VERDICT", o["verdict"])
    mlp = res[:3]; ctrl = res[3]
    nA = sum(o["verdict"]["H1a"] for o in mlp); nB = sum(o["verdict"]["H1b"] == "H1" for o in mlp)
    failA = sum((o["paired_minus_ceil"][1] <= -0.10) for o in mlp); failB = sum(o["verdict"]["H1b"] in ("H2-fac", "H2-comp") for o in mlp)
    ctrl_ok = ctrl["verdict"]["H1a"] and ctrl["verdict"]["H1b"] == "H1"
    overall = ("CONTROL FAILED - no MLP conclusion" if not ctrl_ok else
               "H1 supported" if (nA >= 2 and nB >= 2) else "H1 falsified" if (failA >= 2 or failB >= 2) else "inconclusive")
    print("\nOVERALL:", overall, f"(H1a pass {nA}/3, H1b within {nB}/3; control ok={ctrl_ok})")
    json.dump(res, open("runs/E1_results.json", "w"), indent=1, default=float)
