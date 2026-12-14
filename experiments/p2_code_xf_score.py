"""Score A-gen-xf (FINDINGS 2026-12-14 expectations): medians per (A, B, rule, kind); cells need >= 5 followed items."""
import glob, json, sys
import numpy as np
run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-code-xf"
rows = [r for p in sorted(glob.glob(f"{run}/B_*.json")) for r in json.load(open(p))["rows"]]
res, X = {}, {"in": 0, "out": 0, "n": 0}
for kind in ("nl", "new"):
    for (A, B) in sorted({(r["A"], r["B"]) for r in rows}):
        npass_in = npass_out = 0
        for rule in sorted({r["rule"] for r in rows}):
            U = [r for r in rows if r["A"] == A and r["B"] == B and r["rule"] == rule and r["kind"] == kind]
            if len(U) < 5:
                continue
            md = {k: float(np.median([r[k] for r in U])) for k in U[0] if "|" in k}
            ctrl = max(md["other_in|2"], md["rand|2"])
            pin = md["map_in|2"] >= 0.3 and md["map_in|2"] >= ctrl + 0.2
            pout = md["map_out|2"] >= 0.3 and md["map_out|2"] >= ctrl + 0.2
            npass_in += pin; npass_out += pout
            res[f"{kind}|{A}>{B}|{rule}"] = dict(n=len(U), **{k: round(v, 2) for k, v in md.items()}, pass_in=pin, pass_out=pout)
            print(f"{kind} {A:>10s}>{B:<10s} {rule:7s} n {len(U):2d} own {md['own|2']:.2f} in {md['map_in|2']:.2f} "
                  f"out {md['map_out|2']:.2f} other {md['other_in|2']:.2f} rand {md['rand|2']:.2f}  {pin} {pout}")
        if kind == "nl":
            X["n"] += 1; X["in"] += npass_in >= 2; X["out"] += npass_out >= 2
print("nl pairs with >= 2 rules passing (in / out) of", X["n"], ":", X["in"], X["out"])
print("X1 (map_in, >= 4 of 6 pairs):", X["in"] >= 4, " X2 (map_out):", X["out"] >= 4)
json.dump(dict(cells=res, X=X), open(f"{run}/score.json", "w"), indent=1)
