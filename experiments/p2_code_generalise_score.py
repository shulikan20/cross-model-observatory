"""Score A-gen (FINDINGS 2026-12-14 A-gen expectations). Medians over used items (cells need >= 5 items)."""
import glob, json, sys
import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-code-generalise"
out, G = {}, {"G1": 0, "G2": 0, "G0": 0}
for p in sorted(glob.glob(f"{run}/*.json")):
    if p.endswith("score.json"):
        continue
    d = json.load(open(p)); m = d["model"]; out[m] = {}
    rules = sorted({r["rule"] for r in d["rows"]})
    ok = {"in": 0, "new": 0, "nl": 0}
    for r in rules:
        for kind in ("in", "new", "nl"):
            U = [x for x in d["rows"] if x["rule"] == r and x["kind"] == kind and x["used"]]
            cell = dict(n=len(U))
            if len(U) >= 5:
                med = lambda key: float(np.median([x[key] for x in U]))
                best = None
                for f in ("0.5", "0.75"):
                    for al in ("1", "2"):
                        c, o, q = med(f"code|{f}|{al}"), med(f"other|{f}|{al}"), med(f"rand|{f}|{al}")
                        cell[f"{f}|{al}"] = (round(c, 2), round(o, 2), round(q, 2))
                        if best is None or c - max(o, q) > best[0] - max(best[1], best[2]):
                            best = (c, o, q, f, al)
                cell["best"] = best
                thr = {"in": 0.7, "new": 0.5, "nl": 0.3}[kind]
                passed = best[0] >= thr and (kind == "in" or best[0] >= max(best[1], best[2]) + 0.2)
                cell["pass"] = bool(passed); ok[kind] += passed
                cell["alpha4"] = {f: round(med(f"code|{f}|4"), 2) for f in ("0.5", "0.75")} if f"code|0.5|4" in U[0] else None
            out[m][f"{r}|{kind}"] = cell
            print(m, r, kind, cell)
    G["G0"] += ok["in"] >= 3; G["G1"] += ok["new"] >= 2; G["G2"] += ok["nl"] >= 2
    print(m, "rules passing:", ok)
print("models meeting G0 / G1 / G2:", G, "-> G1:", G["G1"] >= 2, "G2:", G["G2"] >= 2)
json.dump(dict(per=out, G=G), open(f"{run}/score.json", "w"), indent=1, default=str)
