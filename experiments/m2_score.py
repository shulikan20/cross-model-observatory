"""Score M2 / H-042 (FINDINGS 2026-12-14 M2 expectations D1-D2; written before results)."""
import glob, json, os, sys
import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/m2-dissociation"
FR, AL = ["0.25", "0.5", "0.75", "0.9"], ["0.5", "1", "2", "4"]
out = {}
for p in sorted(glob.glob(run + "/*.json")):
    d = json.load(open(p))
    if "rows" not in d:
        continue
    R = [r for r in d["rows"] if r["Ce_v1"] - r["Ce_v2"] >= 1]
    med = lambda f: float(np.median([f(r) for r in R]))
    res = dict(n=len(R), dS_instr=med(lambda r: r["S_instr"] - r["S_base"]), S_base=med(lambda r: r["S_base"]), grid={})
    d1 = []
    for f in FR:
        for a in AL:
            k = f"{f}|{a}"
            g = dict(dS=med(lambda r: r[f"style|{k}|S"] - r["S_base"]),
                     ret=med(lambda r: r[f"style|{k}|Ce"] / r["Ce_v1"] if r["Ce_v1"] > 0 else np.nan) if R else None,
                     de=med(lambda r: (r[f"style|{k}|Cd"] - r["Cd_v2"]) / (r["Cd_v1"] - r["Cd_v2"]) if r["Cd_v1"] != r["Cd_v2"] else np.nan),
                     dS_rand=med(lambda r: r[f"rand|{k}|S"] - r["S_base"]),
                     ret_rand=med(lambda r: r[f"rand|{k}|Ce"] / r["Ce_v1"] if r["Ce_v1"] > 0 else np.nan))
            res["grid"][k] = g
            if g["dS"] >= 3 and g["dS"] >= res["dS_instr"] and g["ret"] >= 0.8 and g["dS_rand"] <= 1:
                d1.append(k)
    d2 = []
    res["content"] = {}
    for f in FR:
        E = med(lambda r: (r[f"content|{f}|Ce"] - r["Ce_v2"]) / (r["Ce_v1"] - r["Ce_v2"]))
        dS = med(lambda r: abs(r[f"content|{f}|S"] - r[f"S_v2|{f}"]))
        res["content"][f] = dict(E=E, dS_abs=dS)
        if E >= 0.6 and dS <= 1:
            d2.append(f)
    res["D1"], res["D2"] = d1, d2
    res["pattern"] = ("dissociable" if d1 and d2 else "one-way (style free)" if d1 else "one-way (content free)" if d2 else
                      ("entangled" if any(g["dS"] >= 3 and g["ret"] < 0.8 for g in res["grid"].values()) else "style not moved"))
    out[d["model"]] = res
out["H-042"] = "supported" if sum(v["pattern"] == "dissociable" for v in out.values() if isinstance(v, dict) and "pattern" in v) >= 2 else "not supported"
for m, v in out.items():
    if isinstance(v, dict):
        print(m, v["n"], "dS_instr", round(v["dS_instr"], 2), "D1", v["D1"], "D2", v["D2"], v["pattern"])
        for k, g in v["grid"].items():
            print("  ", k, {a: round(b, 2) for a, b in g.items()})
        print("   content", {f: {a: round(b, 2) for a, b in x.items()} for f, x in v["content"].items()})
print("H-042:", out["H-042"])
json.dump(out, open(os.path.join(run, "score.json"), "w"), indent=1)
