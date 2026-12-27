"""T2 (docs/37_protocol_T2.md): are a model's confident wrong answers repeated by a retrained twin and by a model from other data?
    python analysis/t2_repeat.py 1B falcon dclm-baseline fineweb-edu"""
import glob, re, sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np
from src.idk import auc
from src.twins import OUT, facts, whole
from t1_pairs import load, tokenizer
from t1_weak import DROP, cv


def repeated(pa, ra, ca, pb, rel, rng=None, top=.2):
    """A's wrong answers among its most confident fifth: mask, whether B gives the same answer, and the chance that B gives it for another subject of the same relation."""
    m = (ca >= np.quantile(ca, 1 - top)) & ~ra; f = {q: np.bincount(pb[rel == q], minlength=300) / (rel == q).sum() for q in np.unique(rel)}; return m, (pa == pb), np.array([f[q][a] for q, a in zip(rel, pa)])


def verdict(other, each_other, gap_hi, habit, gain, rise_lo):
    return dict(repeated=bool(other >= .75 and min(each_other) >= .60), data_hardly_matter=bool(gap_hi < .10), not_habit=bool(habit <= .15), little_gain=bool(max(gain) <= .03), rises_with_size=bool(rise_lo > .05))


def models(size, recipes, F, C, W, keep, ok):
    M = {}
    for r in recipes:
        for f in sorted(glob.glob(f"{OUT}/allenai__DataDecide-{r}-{size}@*.npz")): M[r, f.split("-seed-")[1][:-4]] = [v[ok] for v in load(f, F, C, W, keep)]
    return M


def main(size, recipes, bad=None, draws=2000):
    """bad: file with the facts (id<TAB>answer) whose answer key failed the blind check. Those answers count as neither right nor wrong."""
    F, C = facts(); W, keep = whole(tokenizer()); rel = np.array([x["relation"] for x in F])[keep]; ok = ~np.isin(rel, DROP); rel = rel[ok]; n = len(rel); ids = np.array([x["id"] for x in F])[keep][ok]; B0 = {tuple(l.rstrip("\n").split("\t")[:2]) for l in open(bad)} if bad else set()
    skip = lambda A: np.array([(str(i), C[q][a]) in B0 for i, q, a in zip(ids, rel, A[0])])
    rng = np.random.default_rng(0); fold = rng.integers(0, 5, n); ix = np.arange(n); P = {}
    for z in dict.fromkeys(("90M", size)):
        M = models(z, recipes, F, C, W, keep, ok); P[z] = {"twin": [], "other data": []}; print(f"\n{z}:", n, "facts; right:", {"/".join(k): round(float(v[1].mean()), 3) for k, v in M.items()})
        for a, A in M.items():
            u = ~skip(A); own = np.log(A[2]) - np.log1p(-np.clip(A[2], 0, 1 - 1e-6)); s0 = cv(own[:, None], A[1], fold)[0]; base = auc(s0[A[1]], s0[~A[1] & u]); hi = A[2] >= np.quantile(A[2], .8)
            for b, B in M.items():
                if a == b: continue
                m, same, hab = repeated(A[0], A[1], A[2], B[0], rel); m &= u; s = cv(np.c_[own, B[3][ix, A[0]]], A[1], fold)[0]; w = ~A[1] & ~B[1] & u
                P[z]["twin" if a[0] == b[0] else "other data"].append(dict(m=m, same=same, rep=same[m].mean(), hab=hab[m].mean(), base=base, gain=auc(s[A[1]], s[~A[1] & u]) - base, wrong=m.sum() / hi.sum(), ok=same[hi & A[1]].mean(), all=same[w].mean()))
        print("kind        pairs | confident answers wrong | wrong ones repeated (lowest pair), habit | right ones repeated | any error, both wrong: same | AUC own confidence, gain from B")
        for k, v in P[z].items(): g = lambda x: np.mean([p[x] for p in v]); print(f"{k:11s} {len(v):4d} | {g('wrong'):.3f} | {g('rep'):.3f} ({min(p['rep'] for p in v):.3f}), {g('hab'):.3f} | {g('ok'):.3f} | {g('all'):.3f} | {g('base'):.3f} {g('gain'):+.3f}")
    rep = lambda v, w: np.mean([(w * p["m"] * p["same"]).sum() / max((w * p["m"]).sum(), 1) for p in v]); D = []
    for _ in range(draws): w = np.bincount(rng.integers(0, n, n), minlength=n); t, o, o0 = rep(P[size]["twin"], w), rep(P[size]["other data"], w), rep(P["90M"]["other data"], w); D.append((t, o, t - o, o - o0))
    q = np.percentile(D, [2.5, 97.5], axis=0).round(3).T; print("\n95% intervals: twins", q[0], "other data", q[1], "twins minus other data", q[2], f"other data, {size} minus 90M", q[3])
    o = [p["rep"] for p in P[size]["other data"]]; v = verdict(np.mean(o), o, q[2][1], np.mean([p["hab"] for p in P[size]["other data"]]), [np.mean([p["gain"] for p in P[size][k]]) for k in P[size]], q[3][0]); print(v, "CONFIRMED" if all(v.values()) else "NOT CONFIRMED")


def blind(size, recipes):
    """Every confident wrong answer once, without saying which model gave it or whether another repeats it."""
    F, C = facts(); W, keep = whole(tokenizer()); ok = ~np.isin([x["relation"] for x, k in zip(F, keep) if k], DROP); G = [x for x, k in zip([x for x, k in zip(F, keep) if k], ok) if k]; S = set()
    for A in models(size, recipes, F, C, W, keep, ok).values():
        for i in np.where((A[2] >= np.quantile(A[2], .8)) & ~A[1])[0]: S.add((G[i]["id"], C[G[i]["relation"]][A[0][i]], G[i]["prompt"], G[i]["answer"]))
    for i, a, p, k in sorted(S): print(i, a, p, "key: " + k, sep="\t")


if __name__ == "__main__":
    if sys.argv[1] == "blind": blind(sys.argv[2], sys.argv[3:])
    else: main(sys.argv[1], [x for x in sys.argv[2:] if not x.startswith("bad=")], next((x[4:] for x in sys.argv if x.startswith("bad=")), None))
