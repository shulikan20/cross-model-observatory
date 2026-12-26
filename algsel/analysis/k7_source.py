"""K7 (docs/29_protocol_K7.md).   python analysis/k7_source.py runs/K7_source"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from k5_wild import ci
from k6_rotate import agree, beats, by_option
EX = ("sciq", "arc_easy", "arc_hard")


def measures(d, ex=EX):
    out = [[], [], []]
    for e in ex:
        S = np.array(d["after"][e]); a = np.array(d["answer"][e]); C = by_option(S); P = (C == C.max(-1, keepdims=True)).astype(float); P /= P.sum(-1, keepdims=True)
        out[0].append(beats(C, a)); out[1].append(agree(S) - agree(C)); out[2].append(P[:, np.arange(len(a)), a].mean(0))
    return [np.concatenate(x) for x in out]


def verdict(M, pairs):
    """M[(name, cond, seed)] = measures. Counts for the registered rules."""
    below = sum(ci(M[(n, "random", s)][0])[2] < .5 for n, s in pairs); r = {}
    for c in ("habit", "weak"):
        d = [ci(M[(n, c, s)][0] - M[(n, "random", s)][0]) for n, s in pairs]; r[c] = (sum(x[0] >= .10 and x[1] > 0 for x in d), sum(x[0] < .05 for x in d))
    return below, r


def report(p):
    D = {}
    for f in sorted(os.listdir(p)):
        if f.endswith(".json"): d = json.load(open(f"{p}/{f}")); D[(d["name"], d["cond"], d["seed"])] = d
    M = {k: measures(d) for k, d in D.items()}; f = lambda x: "%.3f [%.3f, %.3f]" % ci(x)
    print(f"{'':24}{'truth (0.5 = none)':24}{'letter habit':26}{'marks (0.25)':24}picks A-D")
    for k in sorted(M): L = np.concatenate([np.array(D[k]["after"][e]).argmax(-1).ravel() for e in EX]); print(f"{k[0]:12}{k[1]:8}{k[2]:<4}{f(M[k][0])}  {f(M[k][1])}  {f(M[k][2])}  {np.round(np.bincount(L, minlength=4) / len(L), 2)}   truth by exam {[round(float(measures(D[k], (e,))[0].mean()), 3) for e in EX]}")
    pairs = sorted({(n, s) for n, c, s in M if all((n, c2, s) in M for c2 in ("random", "habit", "weak"))})
    for n, s in pairs: print(n, s, *[f"{c} minus random, truth: {f(M[(n, c, s)][0] - M[(n, 'random', s)][0])}" for c in ("habit", "weak")], sep="   ")
    if pairs: b, r = verdict(M, pairs); print(f"VERDICT over {len(pairs)} pairs: random arm below 0.5 in {b}; at least 0.10 above random: habit {r['habit'][0]}, weak {r['weak'][0]}; below 0.05: habit {r['habit'][1]}, weak {r['weak'][1]}")


if __name__ == "__main__": report(sys.argv[1] if len(sys.argv) > 1 else "runs/K7_source")
