"""K6 (docs/28_protocol_K6.md).   python analysis/k6_rotate.py runs/K6_rotate"""
import itertools, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__)); from k5_wild import ci


def by_option(S):
    """S[r, item, letter] -> C[r, item, option]: option i stood at letter (i + r) mod 4."""
    return np.stack([S[r][:, [(i + r) % 4 for i in range(4)]] for r in range(4)])


def agree(S):
    """Per item, over the six pairs of rotations: chance that the two choices are the same, ties shared."""
    P = (S == S.max(-1, keepdims=True)).astype(float); P /= P.sum(-1, keepdims=True)
    return np.mean([(P[a] * P[b]).sum(-1) for a, b in itertools.combinations(range(4), 2)], 0)


def beats(C, ans):
    M = C.mean(0); r = M[np.arange(len(M)), ans][:, None]; return ((r > M).sum(1) + ((r == M).sum(1) - 1) / 2) / 3


def report(p):
    I = json.load(open(f"{p}/items.json")); ans = np.array([q[2] for q in I["rot0"]]); f = lambda x: "%.3f [%.3f, %.3f]" % ci(x)
    for o in ("none", "physics", "physics_key"):
        if not os.path.exists(f"{p}/{o}.json"): continue
        D = json.load(open(f"{p}/{o}.json"))["scores"]; S = np.array([D[f"rot{r}"] for r in range(4)]); C = by_option(S); L, K = agree(S), agree(C)
        marks = np.mean([(lambda P: (P / P.sum(1, keepdims=True))[np.arange(len(ans)), ans])((c == c.max(1, keepdims=True)).astype(float)) for c in C], 0)
        print(f"{o:12} marks over rotations {f(marks)}  picks A-D {np.bincount(S.argmax(-1).ravel(), minlength=4) / S[..., 0].size}\n{'':12} same letter {f(L)}  same option {f(K)}  letter minus option {f(L - K)}\n{'':12} right option beats a wrong one, letter habit averaged out {f(beats(C, ans))}")


if __name__ == "__main__": report(sys.argv[1] if len(sys.argv) > 1 else "runs/K6_rotate")
