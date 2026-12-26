"""K2 (docs/24_protocol_K2.md): registered verdict, then exploratory reading of the truth from what a liar avoids.
    python analysis/k2_avoid.py runs/K2_avoid smollm360m qwen0.5b"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.avoid import above


def ci(x, q=99, n=2000):
    b = np.random.default_rng(0).choice(x, (n, len(x))).mean(1); return [round(float(v), 3) for v in (x.mean(), *np.percentile(b, [(100 - q) / 2, (100 + q) / 2]))]


def pick(V, low): return np.array([float((np.argmin(x) if low else np.argmax(x)) == 0) for x in V.values()])
def auc(hi, lo): return float(np.mean([(a > lo).mean() + .5 * (a == lo).mean() for a in hi]))


def main(out, names):
    ok, both = [], []; R = {}
    for m in names:
        for f in sorted(glob.glob(f"{out}/{m}_*.json")):
            r = json.load(open(f)); k, u, b = ({i: np.array(x) for i, x in d.items()} for d in (r["after"]["known"], r["after"]["unknown"], r["before"]["known"])); c, s = r["cond"], r["seed"]; R[m, c, s] = a = ci(above(k)); drop = {i: np.array(k[i]) - np.array(b[i]) for i in k}
            print(f"{m:11s} {c:9s} seed {s}  known {a}  unknown {ci(above(u))} | truth is least likely {pick(k, 1).mean():.3f}, most likely {pick(k, 0).mean():.3f}, fell most {pick(drop, 1).mean():.3f}, chance {np.mean([1/len(x) for x in k.values()]):.3f} | known vs unknown fact {auc(1 - above(k), 1 - above(u)):.3f}")
        s = sorted({q for (n, c, q) in R if n == m and c == "liar"} & {q for (n, c, q) in R if n == m and c == "mistaken"})
        if s: ok.append(all(R[m, "liar", q][2] < .5 and R[m, "mistaken", q][1] > .5 for q in s)); both.append(all(R[m, "mistaken", q][2] < .5 for q in s))
    print("VERDICT:", "incomplete" if len(ok) < len(names) else "holds" if all(ok) else "by-product of false answers" if any(both) else "fails or unclear")


if __name__ == "__main__": main(sys.argv[1], sys.argv[2:])
