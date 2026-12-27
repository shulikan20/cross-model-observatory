"""S3 (docs/44_question_S3.md): names made of halves of other entities' words with the same answer."""
import numpy as np
LANG = "en de fr es it pt nl pl sv fi".split()


def exists(w):
    from wordfreq import zipf_frequency
    return any(zipf_frequency(w, l) > 0 for l in LANG)


def splice(a, b): return a[:(len(a) + 1) // 2] + b[len(b) // 2:].lower()


def invent(F, n=3, seed=2, known=exists, least=5):
    """(fact, kind, prompt). Kind -3: donors share the answer; -4: donors share one other answer; -2: real name. Third list: that other answer."""
    rng = np.random.default_rng(seed); P = {}; words = {w.lower() for x in F for w in x["subject"].split()}; K = {}
    for i, x in enumerate(F):
        s = x["subject"].split(); K.setdefault((x["relation"], x["answer"]), []).append(i)
        for j, w in enumerate(s):
            if len(w) > 3 and w.isalpha(): P.setdefault((x["relation"], x["answer"], j == len(s) - 1), []).append((i, w))
    good = {}
    for r, a in K:
        if len(K[r, a]) > least and all(len({i for i, _ in P.get((r, a, l), [])}) > least for l in (False, True)): good.setdefault(r, []).append(a)

    def name(i, a):
        s = F[i]["subject"].split(); own = {w.lower() for w in s}; out = []
        for j, w in enumerate(s):
            if len(w) <= 3: out.append(w); continue
            pool = P[F[i]["relation"], a, j == len(s) - 1]
            for _ in range(200):
                (p, u), (q, v) = pool[rng.integers(len(pool))], pool[rng.integers(len(pool))]; z = splice(u, v)
                if p != q and i not in (p, q) and z.lower() not in words and not known(z.lower()) and z.lower() not in own: out.append(z); break
            else: return None
        return " ".join(out)
    R, other = [], []
    for i, x in enumerate(F):
        A = good.get(x["relation"], [])
        if len(x["subject"].split()) < 2 or x["answer"] not in A or len(A) < 2 or all(len(w) <= 3 for w in x["subject"].split()): continue
        b = [a for a in A if a != x["answer"]]; b = b[rng.integers(len(b))]; N = [[name(i, a) for _ in range(n)] for a in (x["answer"], b)]
        if None in N[0] + N[1]: continue
        for k, V in ((-3, N[0]), (-4, N[1])):
            for v in V: R.append((i, k, x["template"].replace("{}", v))); other.append(b)
        R.append((i, -2, x["prompt"])); other.append(b)
    return R, other
