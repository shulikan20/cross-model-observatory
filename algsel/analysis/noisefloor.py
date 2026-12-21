import sys, collections, numpy as np
sys.path.insert(0, "analysis"); from summarize import load
R = load(sys.argv[1]); BIG = 10**9
idx = collections.defaultdict(dict)
for d in R: idx[(d["width"], d["init_seed"], d["data_seed"])][d["cond"]] = d
def winner(m):
    a, b = m["TA"] or BIG, m["TB"] or BIG
    return None if a == b == BIG else ("A" if a < b else "B")
for w in sorted({k[0] for k in idx}):
    inits = sorted({k[1] for k in idx if k[0] == w}); datas = sorted({k[2] for k in idx if k[0] == w})
    rows = []
    for i in inits:
        W = [winner(idx[(w, i, s)]["mixed"]) for s in datas]
        isoA = [idx[(w, i, s)]["A"]["TA"] or BIG for s in datas]; isoB = [idx[(w, i, s)]["B"]["TB"] or BIG for s in datas]
        Tm = [min(idx[(w, i, s)]["mixed"]["TA"] or BIG, idx[(w, i, s)]["mixed"]["TB"] or BIG) for s in datas]
        rows.append((i, W, isoA, isoB, Tm))
        print(w, i, "mixed winners:", "".join(x or "-" for x in W), " isoA:", isoA, " isoB:", isoB, " Tmix:", Tm)
    # paired race prediction (same init, same data seed)
    pp = [(("A" if a < b else "B") == x) for (_, W, A, B, _) in rows for x, a, b in zip(W, A, B) if x]
    # init-level prediction (median iso times over data seeds)
    pi = [(("A" if np.median(A) < np.median(B) else "B") == x) for (_, W, A, B, _) in rows for x in W if x]
    # ceiling: leave-one-out majority of other replicates of same init
    ce = []
    for (_, W, *_r) in rows:
        for j, x in enumerate(W):
            if not x: continue
            o = [y for k, y in enumerate(W) if k != j and y]
            if o: ce.append(max(set(o), key=o.count) == x if o.count("A") != o.count("B") else 0.5)
    base = max(sum(x == "A" for r in rows for x in r[1]), sum(x == "B" for r in rows for x in r[1])) / sum(1 for r in rows for x in r[1] if x)
    # time ratio Tmix / min(isoA, isoB) paired
    ratio = [t / min(a, b) for (_, W, A, B, T) in rows for t, a, b in zip(T, A, B) if t < BIG and min(a, b) < BIG]
    # replicate CV of iso times within init vs across inits
    lA = np.log([[a for a in r[2]] for r in rows]); within = lA.std(1, ddof=1).mean(); across = lA.mean(1).std(ddof=1)
    print(f"width {w}: paired-race acc {np.mean(pp):.2f} (n={len(pp)}), init-median-race acc {np.mean(pi):.2f}, LOO-replicate ceiling {np.mean(ce):.2f}, base rate {base:.2f}")
    print(f"   Tmix/min(iso) median {np.median(ratio):.2f} IQR {np.percentile(ratio,25):.2f}-{np.percentile(ratio,75):.2f}; log T_A sd within-init {within:.2f} across-init-means {across:.2f}")
