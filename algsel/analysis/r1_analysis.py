"""Analysis fixed in docs/11_protocol_R1.md.   python analysis/r1_analysis.py [runs/R1_rule_choice/raw]"""
import glob, itertools, json, sys
from collections import defaultdict
import numpy as np

SEEDS, CAP = 5, 800


def rank(x):
    x = np.asarray(x, float); r = np.empty(len(x)); r[np.argsort(x, kind="mergesort")] = np.arange(len(x))
    for v in np.unique(x):
        r[x == v] = r[x == v].mean()
    return r


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def score(rows):
    """rows of one model -> {pair: dict}. share = share of answers following the first rule of the pair on conflict sentences."""
    T, bits, share, solved = {}, {}, {}, {}
    for x in rows:
        k = (tuple(x["rule"]), x["seed"])
        if len(x["rule"]) == 1:
            T[k] = x["T"] or CAP; bits[k] = x["bits"]
        else:
            share[k] = x["ev"][-1][2]; solved[k] = x["ev"][-1][1]
    F = sorted({k[0][0] for k in T}); out = {}
    for p in sorted({k[0] for k in share}):
        a, b = p; S = range(SEEDS)
        ta, tb = [np.array([T[((r,), s)] for s in S], float) for r in p]
        ca, cb = [np.array([bits[((r,), s)] for s in S], float) for r in p]
        sh = np.array([share[(p, s)] for s in S])
        sign = 1 if np.median(ta) < np.median(tb) else -1
        ratio = max(np.median(ta), np.median(tb)) / min(np.median(ta), np.median(tb))
        clear = bool((sign * (tb - ta) > 0).all() and (sign * (cb - ca) > 0).all() and ratio >= 1.5)
        easy = sh if sign == 1 else 1 - sh  # share following the easier rule
        kind = "hit" if (easy >= .6).all() else "miss" if (easy <= .4).all() else "mixed"
        out[p] = {"clear": clear, "ratio": float(ratio), "easier": a if sign == 1 else b, "easy_share": easy.tolist(), "kind": kind, "share": sh.tolist(),
                  "dT": float(np.log(np.median(tb) / np.median(ta))), "dbits": float(np.log(np.median(cb) / np.median(ca))), "solved": min(solved[(p, s)] for s in S)}
    med = {f: (float(np.median([T[((f,), s)] for s in range(SEEDS)])), float(np.median([bits[((f,), s)] for s in range(SEEDS)]))) for f in F}
    return out, med


def main(raw):
    data = defaultdict(list)
    for f in glob.glob(raw + "/*.jsonl"):
        data[f.split("/")[-1].split(".")[0]] += [json.loads(x) for x in open(f)]
    miss, valid = defaultdict(list), []
    for m, rows in sorted(data.items()):
        assert len({(tuple(x["rule"]), x["seed"]) for x in rows}) == len(rows) == SEEDS * 78, (m, len(rows))
        out, med = score(rows); C = {p: v for p, v in out.items() if v["clear"]}
        print(f"\n== {m}: {len(C)} clear pairs of {len(out)}; unsolved joint runs (<0.9): {sum(v['solved'] < .9 for v in out.values())}")
        print("  alone, steps/bits:", ", ".join(f"{f} {t:.0f}/{b:.0f}" for f, (t, b) in sorted(med.items(), key=lambda z: z[1][1])))
        print("  clear pairs:", {k: sum(v["kind"] == k for v in C.values()) for k in ("hit", "miss", "mixed")})
        P = list(out)
        print(f"  all pairs: rank correlation of adoption with steps {spearman([out[p]['dT'] for p in P], [np.mean(out[p]['share']) for p in P]):+.2f}, with code length "
              f"{spearman([out[p]['dbits'] for p in P], [np.mean(out[p]['share']) for p in P]):+.2f}; seeds 0-2 against 3-4 "
              f"{spearman([np.mean(out[p]['share'][:3]) for p in P], [np.mean(out[p]['share'][3:]) for p in P]):+.2f}")
        if len(C) >= 20:
            valid.append(m)
        for p, v in sorted(C.items(), key=lambda z: np.mean(z[1]["easy_share"])):
            if v["kind"] == "miss":
                miss[p].append(m)
                print(f"    miss {p}: easier {v['easier']} x{v['ratio']:.1f}, followed in {np.mean(v['easy_share']):.2f}")
    rep = {p: ms for p, ms in miss.items() if len([m for m in ms if m in valid]) >= 2}
    print(f"\nmodels with 20+ clear pairs: {len(valid)}; pairs missed in 2+ models: {len(rep)}")
    for p, ms in rep.items():
        print("  ", p, ms)
    print("GATE:", "UNDECIDED" if len(valid) < 2 else "GO ON" if len(rep) >= 4 else "STOP")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/R1_rule_choice/raw")
