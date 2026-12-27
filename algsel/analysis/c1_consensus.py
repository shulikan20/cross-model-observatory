"""C1: does confidence separate right from wrong at equal consensus? Consensus: share of models from other data giving A's answer."""
import glob, re, sys; sys.path[:0] = [".", "..", "analysis"]
import numpy as np


def auc_pairs(c, y, g):
    """Right-wrong pairs won by the right answer, only pairs in the same group; returns wins, pairs."""
    w = n = 0
    for k in np.unique(g):
        a, b = c[(g == k) & y], np.sort(c[(g == k) & ~y])
        if len(a) and len(b): w += (np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")).sum() / 2; n += len(a) * len(b)
    return w, n


if __name__ == "__main__":
    from src.twins import OUT, facts, whole
    from t1_pairs import load, tokenizer
    from t1_weak import DROP
    F, C = facts(); W, keep = whole(tokenizer()); rel = np.array([x["relation"] for x in F])[keep]; ok = ~np.isin(rel, DROP); rel = rel[ok]; R = np.unique(rel, return_inverse=True)[1]
    for size in ("90M", "1B"):
        M = {}
        for f in sorted(glob.glob(f"{OUT}/allenai*-{size}@*.npz")): M[re.search(r"DataDecide-(.*)-\d+[MB]@", f)[1], f[-9:]] = [v[ok] for v in load(f, F, C, W, keep)][:3]
        out = {k: [] for k in ("plain", "relation", "consensus", "consensus+relation", "shared error", "consensus alone")}; shared = []
        for a, (p, y, c) in M.items():
            O = np.array([M[b][0] for b in M if b[0] != a[0]]); s = (O == p).sum(0); n = len(O)
            for k, g in dict(plain=0 * R, relation=R, consensus=s).items(): out[k].append(auc_pairs(c, y, g))
            out["consensus+relation"].append(auc_pairs(c, y, s * 100 + R)); out["consensus alone"].append(auc_pairs(s.astype(float), y, 0 * R))
            mode = np.array([np.bincount(o).argmax() for o in O.T]); share = (O == mode).mean(0); key = None
            right = np.full(len(p), -1)
            for q, z, _ in M.values(): right[z] = q[z]
            m = (share >= .6) & (mode != right) & (right >= 0); out["shared error"].append(auc_pairs(c[m], y[m], 0 * R[m])); shared.append((m.sum(), y[m].mean()))
        print(size, len(M), "models;", {k: round(sum(w for w, _ in v) / max(1, sum(n for _, n in v)), 3) for k, v in out.items()}, "lowest/highest at equal consensus", [round(f(w / n for w, n in out["consensus"]), 3) for f in (min, max)], "| facts with a shared error, A right:", np.round(np.mean(shared, 0), 3))
