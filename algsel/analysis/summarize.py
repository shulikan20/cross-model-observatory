import json, glob, sys, collections, numpy as np
def T(log, key, thr=0.9):
    for l in log:
        if l[key] >= thr: return l["step"]
    return None
def load(name):
    R = []
    for f in glob.glob(f"runs/{name}/raw/*.json"):
        r = json.load(open(f)); c = r["cfg"]; L = r["log"]
        d = dict(c); d["TA"] = T(L, "accA"); d["TB"] = T(L, "accB"); d["final"] = L[-1]; d["log"] = L
        R.append(d)
    return R
if __name__ == "__main__":
    R = load(sys.argv[1]); idx = collections.defaultdict(dict)
    for d in R: idx[(d["width"], d["init_seed"], d["data_seed"])][d["cond"]] = d
    for w in sorted({k[0] for k in idx}):
        print("width", w)
        for k in sorted(k for k in idx if k[0] == w):
            c = idx[k]
            if not all(x in c for x in ["A","B","mixed"]): continue
            m = c["mixed"]; win = "A" if (m["TA"] or 1e9) < (m["TB"] or 1e9) else ("B" if m["TB"] else "-")
            pred = "A" if (c["A"]["TA"] or 1e9) < (c["B"]["TB"] or 1e9) else "B"
            print(f"  seed{k[1]:2d} isoA={c['A']['TA']} isoB={c['B']['TB']} | mix TA={m['TA']} TB={m['TB']} win={win} pred={pred} prefA={m['final']['prefA']:.2f}")
