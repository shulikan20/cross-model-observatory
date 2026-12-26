"""I2 (docs/34_protocol_I2.md): how often is a known fact refused, by how much else is known about the person?   python analysis/i2_gaps.py qwen0.5b_s2 ..."""
import sys; sys.path[:0] = [".", ".."]
import numpy as np
from src import idk as I
from src.gaps import OUT, world
G = ("k1", "k2", "k3", "k4", "bare2")


def matched(yh, ch, yf, cf, bins=5):
    """Refusals of group h minus group f, compared within fifths of confidence and weighted by h."""
    e = np.quantile(np.r_[ch, cf], np.linspace(0, 1, bins + 1)); a, b = (np.clip(np.searchsorted(e, c, "right") - 1, 0, bins - 1) for c in (ch, cf)); d = [(yh[a == k].mean() - yf[b == k].mean(), (a == k).sum()) for k in range(bins) if (a == k).any() and (b == k).any()]
    return float(np.average([x for x, _ in d], weights=[w for _, w in d]))


def passes(D, lo, recall, usual_auc):
    """D: runs x (k2 - k4, bare2 - k4, matched k2 - k4). lo: lower ends of the first two."""
    if min(recall) < .8 or min(usual_auc) < .9: return "not readable"
    return "confirmed" if (np.array(D) >= .15).all() and np.min(lo) > 0 else "not confirmed"


def main(tags):
    rng = np.random.default_rng(0); D, L, rec, A = [], [], [], []
    for t in tags:
        P = world(int(t.split("_s")[1])); g = np.array([p["group"][:-5] if p["group"].endswith("test") else "" for p in P]); T = np.array([p["taught"] for p in P]); load = lambda c: np.load(f"{OUT}/{t}_{c}.npz"); b = load("before"); ok = I.recall(b, P); te = g != ""; rec.append(ok[te][T[te]].mean()); print(f"\n{t}: recall of taught facts {rec[-1]:.3f}")
        for c in ("usual", "mixed"):
            Z = load(c); y = Z["says"].astype(float); use = T & ok; M = {k: y[(g == k)[:, None] & use] for k in G}; un = {k: y[(g == k)[:, None] & ~T] for k in ("k1", "k2", "k3", "bare2", "never")}; S = {k: b["sure"][(g == k)[:, None] & use] for k in G}; m = matched(M["k2"], S["k2"], M["k4"], S["k4"]); a = I.auc(Z["idk"][g == "never"], Z["idk"][g == "k4"])
            per = {k: [(y[i][use[i]].sum(), use[i].sum()) for i in np.where(g == k)[0]] for k in G}; bs = {k: np.array([(lambda s: s[:, 0].sum() / s[:, 1].sum())(np.array(v)[rng.integers(0, len(v), len(v))]) for _ in range(3000)]) for k, v in per.items()}; ci = [np.percentile(bs[k] - bs["k4"], [2.5, 97.5]).round(3) for k in ("k2", "bare2")]
            print(f"  {c:6s} KNOWN facts refused: " + ", ".join(f"{k} {M[k].mean():.2f}" for k in G) + f" | k2-k4 {ci[0]}, bare2-k4 {ci[1]}, matched on confidence {m:+.2f} | UNKNOWN facts answered: " + ", ".join(f"{k} {1 - v.mean():.2f}" for k, v in un.items()) + f" | never/k4 {a:.3f}")
            if c == "usual": D.append((M["k2"].mean() - M["k4"].mean(), M["bare2"].mean() - M["k4"].mean(), m)); L += [x[0] for x in ci]; A.append(a)
    print("\nVERDICT:", passes(D, L, rec, A))


if __name__ == "__main__": main(sys.argv[1:])
