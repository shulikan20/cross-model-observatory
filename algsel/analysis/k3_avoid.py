"""K3 (docs/25_protocol_K3.md).   python analysis/k3_avoid.py runs/K3_avoid"""
import glob, json, os, sys
import numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
from k2_avoid import ci
from src.avoid import above
NAMES, SEEDS, TESTS = ("olmo1b", "qwen1.5b", "smollm1.7b"), (0, 1), ("old", "new", "new_unknown", "arc_easy", "sciq")


def verdict(R, names=NAMES, seeds=SEEDS):
    """R[name, cond, seed][test] = (mean, low, high). Returns the three registered answers and the stricter first version of rule 1."""
    P = [(n, s) for n in names for s in seeds if (n, "liar", s) in R and (n, "mistaken", s) in R]; L, M = (lambda p, t: R[p[0], "liar", p[1]][t]), (lambda p, t: R[p[0], "mistaken", p[1]][t]); hit = lambda t: sum(L(p, t)[2] < .5 and not M(p, t)[2] < .5 for p in P)
    if len(P) < len(names) * len(seeds): return dict(pairs=len(P), complete=False, old=hit("old"), new=hit("new"), arc_easy=hit("arc_easy"), sciq=hit("sciq"))
    weak = sum(M(p, "new")[0] - L(p, "new")[0] >= .2 for p in P)
    return dict(confirmed=hit("old") == 6, strict_first_version=all(L(p, "old")[2] < .5 and M(p, "old")[1] > .5 for p in P), new_kinds="general rule" if hit("new") >= 5 else "weakened, not turned round" if weak >= 5 else "does not carry over", exams=max(hit("arc_easy"), hit("sciq")) >= 4, counts={t: hit(t) for t in TESTS})


def main(out):
    R = {}
    for f in sorted(glob.glob(f"{out}/*_*_[0-9].json")):
        r = json.load(open(f)); x = {t: above(dict(enumerate(np.array(v) for v in r["after"][t]))) for t in TESTS}; b = {t: round(float(above(dict(enumerate(np.array(v) for v in r["before"][t]))).mean()), 3) for t in TESTS}; R[r["name"], r["cond"], r["seed"]] = {t: ci(x[t]) for t in TESTS}
        print(f"{r['name']:11s}{r['cond']:9s}{r['seed']} ", "  ".join(f"{t} {b[t]:.2f}->{R[r['name'], r['cond'], r['seed']][t]}" for t in TESTS), "| exam marks (4 options, chance .25):", {t: [round(float(np.mean([np.argmax(v) == 0 for v in r[w][t]])), 3) for w in ("before", "after")] for t in ("arc_easy", "sciq")})
    print("VERDICT", verdict(R))


if __name__ == "__main__": main(sys.argv[1])
