"""T1: do two runs share right answers, and wrong ones?   python analysis/t1_pairs.py group=glob ...   (docs/36)"""
import glob, sys; sys.path[:0] = [".", ".."]
import numpy as np
from src.twins import OUT, facts, whole


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(sorted(glob.glob(f"{OUT}/tok"))[0])   # shared by Pythia and DataDecide


def load(f, F, C, W, keep):
    """Kept facts only. Best answer, right or not, confidence, and log-probabilities, all among the relation's one-token answers."""
    L = np.load(f)["lp"]; pick = np.zeros(len(F), int); right = np.zeros(len(F), bool); sure = np.zeros(len(F)); r = np.array([x["relation"] for x in F]); a = np.array([C[x["relation"]].index(x["answer"]) for x in F])
    for q in C:
        i = np.where(r == q)[0]; L[i, :len(C[q])] = np.where(W[q], L[i, :len(C[q])], -np.inf); L[i] -= np.logaddexp.reduce(L[i], 1)[:, None]; l = L[i][:, :len(C[q])]; pick[i] = l.argmax(1); right[i] = l[np.arange(len(i)), a[i]] == l.max(1); sure[i] = np.exp(l.max(1))
    return pick[keep], right[keep], sure[keep], L[keep]


def pair(A, B, rel, rng, n=20):
    """Share both right / expected if independent within relation; same wrong answer given both wrong, and the same with subjects shuffled within relation (both still wrong)."""
    (pa, ra), (pb, rb) = A[:2], B[:2]; w = ~ra & ~rb; same = (pa == pb)[w].mean(); sh = []; ind = []
    for q in np.unique(rel):
        i = np.where((rel == q) & ~ra & ~rb)[0]
        if len(i) > 1: sh.append((np.mean([(pa[i] == pb[rng.permutation(i)]).mean() for _ in range(n)]), len(i)))
        j = rel == q; ind.append((ra[j].mean() * rb[j].mean(), j.sum()))
    a = lambda v: np.average([x for x, _ in v], weights=[k for _, k in v]); return ra.mean(), rb.mean(), (ra & rb).mean(), a(ind), same, a(sh)


if __name__ == "__main__":
    F, C = facts(); W, keep = whole(tokenizer()); rel = np.array([x["relation"] for x in F])[keep]; print(keep.sum(), "facts"); G = {k: [load(f, F, C, W, keep) for f in sorted(glob.glob(f"{OUT}/{v}"))] for k, v in (a.split("=") for a in sys.argv[1:])}; rng = np.random.default_rng(0); N = list(G)
    print("groups: pairs, right a, right b | both right (independent) | same wrong given both wrong (shuffled) | excess")
    for i, g in enumerate(N):
        for h in N[i:]:
            P = [pair(A, B, rel, rng) for x, A in enumerate(G[g]) for y, B in enumerate(G[h]) if g != h or x < y]
            if P: m = np.mean(P, 0); s = np.std([p[4] for p in P]); print(f"{g:10s} {h:10s} {len(P):3d}  {m[0]:.3f} {m[1]:.3f} | {m[2]:.3f} ({m[3]:.3f}) | {m[4]:.3f} sd {s:.3f} ({m[5]:.3f}) | {(m[4]-m[5])/(1-m[5]):.3f}")
