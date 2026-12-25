"""EXPLORATORY, written after the gate was read, except the easier-rule count (announced in the third note).   python analysis/r2_extra.py"""
import glob, json, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, ".")
from analysis.r2_analysis import table

load = lambda p: [json.loads(x) for f in glob.glob(p) for x in open(f)]
T = {"baseline": table(load("runs/R1_rule_choice/raw/EleutherAI__pythia-70m.*.jsonl"))}
for m in ("adamw_fast", "sgd", "lora"):
    T[m] = table(load(f"runs/R2_rule_method/raw/{m}.*.jsonl"))
Wb, Bb, Sb = T["baseline"]; P = sorted(Wb); easy = lambda B, p: min(p, key=lambda r: B[r])
r1 = load("runs/R1_rule_choice/raw/EleutherAI__pythia-70m.*.jsonl")
for m, (W, B, S) in T.items():
    dec = [p for p in P if W[p]]; mean = np.array([np.mean(S[p]) for p in P]); mb = np.array([np.mean(Sb[p]) for p in P])
    gap = np.array([np.log(B[p[1]] / B[p[0]]) for p in P])
    print(f"{m}: decided {len(dec)}, easier rule wins {sum(W[p] == easy(B, p) for p in dec)}/{len(dec)}; mean share over seeds: easier rule > 50% in {sum((x > .5) == (g > 0) for x, g in zip(mean, gap))}/66; rank corr share-gap {spearmanr(mean, gap)[0]:+.2f}; share vs baseline share {spearmanr(mean, mb)[0]:+.2f}")
    if m != "baseline":
        d = [p for p in P if easy(B, p) != easy(Bb, p)]
        f = [(p, W[p]) for p in d if W[p]]
        print(f"   order of ease differs from baseline in {len(d)} pairs; decided {len(f)}: winner is the one easier under {m} {sum(w == easy(B, p) for p, w in f)}, under baseline {sum(w == easy(Bb, p) for p, w in f)}")
    print("   unsolved pairs", sum(any(x["ev"][-1][1] < .9 for x in [y]) for y in (r1 if m == "baseline" else load(f"runs/R2_rule_method/raw/{m}.*.jsonl")) if len(y["rule"]) == 2 and y["seed"] < 3), "of 198 runs; losers:", [p for p in dec if W[p] != easy(B, p)])
    print("   bits alone:", {k: round(v) for k, v in sorted(B.items(), key=lambda t: t[1])})
