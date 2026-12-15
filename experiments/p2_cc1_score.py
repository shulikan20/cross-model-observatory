"""Score CC-1 (FINDINGS pre-registration "CC-1"). Usage: python -m experiments.p2_cc1_score [run_name]"""
import json
import os
import sys

import numpy as np

SPARE = 0.10 if any(a.endswith("-test") for a in sys.argv[1:]) else 0.05  # H-074: 0.10, set before the test run
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SIZE, POS = ["maxmin", "mm2", "an_big"], ["firstsec", "fs2", "nm_first"]


def first_larger(row):
    """True if operand 1 is the larger, from the item (rule||query); None for position rules without a size order."""
    rule, q = row["item"].split("||")
    x, y = q.replace(" So ", "").rstrip(" =").split(" ")[0::2]
    try:
        return int(x) > int(y)
    except ValueError:
        pass
    from lab.data.rules import ANIMAL_TIERS
    rank = {w: i for i, t in enumerate(ANIMAL_TIERS) for w in t}
    if x in rank and y in rank:
        return rank[x] > rank[y]
    if " coins" in rule:
        u = int(rule.split(" has ")[1].split(" ")[0]); v = int(rule.split(" has ")[2].split(" ")[0])
        return None if u == v else u > v
    return None


def competent(rows, T):
    R = [r for r in rows if r["target"] == T]
    used = [r for r in R if r["used"]]
    ok = len(R) > 0 and np.mean([r["Mc"] - r["Mf"] >= 1 for r in R]) >= 0.8 and len(used) >= 5
    if T in SIZE:
        fl = [first_larger(r) for r in used]
        ok = ok and sum(f is True for f in fl) >= 3 and sum(f is False for f in fl) >= 3
    return ok, len(used), len(R)


def boot_band(M, rng, n=1000):
    """M [items, doses] -> median curve and 90% band."""
    B = np.stack([np.median(M[rng.integers(0, len(M), len(M))], 0) for _ in range(n)])
    return np.median(M, 0), np.percentile(B, 5, 0), np.percentile(B, 95, 0)


def rescaled_copy(al, own, lo, hi, src):
    """Is there c in [1/8, 8] with src(a) inside the own band at c*a for >= 3 doses where c*a is inside the dose range?"""
    la = np.log(al)
    for c in np.exp(np.linspace(np.log(1 / 8), np.log(8), 49)):
        x = la + np.log(c)
        ok = (x >= la[0] - 1e-9) & (x <= la[-1] + 1e-9)
        if ok.sum() < 3:
            continue
        l_, h_ = np.interp(x[ok], la, lo), np.interp(x[ok], la, hi)
        if np.all((src[ok] >= l_ - 0.05) & (src[ok] <= h_ + 0.05)):
            return float(c)
    return None


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "p2-cc1"
    run = os.path.join(ROOT, "runs", name)
    rng = np.random.default_rng(0)
    out, lines = {}, []
    for fn in sorted(os.listdir(run)):
        if not fn.endswith(".json") or fn in ("score.json",):
            continue
        d = json.load(open(os.path.join(run, fn)))
        m, rows = d["model"], d["rows"]
        al = np.array(sorted({float(k.split("|")[2]) for r in rows for k in r if k.startswith("own|")}))
        fr = sorted({k.split("|")[1] for r in rows for k in r if k.startswith("own|")})[0]
        abl_fr = sorted({k.split("|")[1] for r in rows for k in r if k.startswith("mid|")})
        res = dict(competent={}, dose={}, ablation={}, neutral={})
        lines.append(f"== {m}")
        for T in sorted({r["target"] for r in rows}):
            ok, nu, nt = competent(rows, T)
            res["competent"][T] = dict(ok=bool(ok), used=nu, n=nt)
            lines.append(f"  {T:9s} competent={ok} used {nu}/{nt}")
            if not ok:
                continue
            U = [r for r in rows if r["target"] == T and r["used"]]
            srcs = sorted({k.split("|")[0] for k in U[0] if k.count("|") == 2})
            mat = {s: np.array([[r[f"{s}|{fr}|{a:g}"] for a in al] for r in U]) for s in srcs}
            o_med, o_lo, o_hi = boot_band(mat["own"], rng)
            rmax = max(np.max(np.abs(np.median(mat[s], 0))) for s in srcs if s.startswith("rand"))
            dres = dict(own=o_med.tolist(), own_lo=o_lo.tolist(), own_hi=o_hi.tolist(), rand_max=float(rmax),
                        sham=float(np.median([r[f"sham|{fr}"] for r in U])), src={})
            for s in srcs:
                if s == "own" or s.startswith("rand"):
                    continue
                med = np.median(mat[s], 0)
                c = rescaled_copy(al, o_med, o_lo, o_hi, med)
                e = dict(curve=med.tolist(), rescale=c, geo=d["geo"].get(f"{fr}|{s}|{T}"))
                if T in SIZE:
                    fl = np.array([first_larger(r) for r in U])
                    e["by_order"] = {o: np.median(mat[s][fl == v], 0).tolist() for o, v in (("hi_first", True), ("hi_second", False))
                                     if (fl == v).sum() >= 3}
                dres["src"][s] = e
                lines.append(f"     dose {s:8s} {' '.join(f'{x:+.2f}' for x in med)}  rescale={c}  cos={e['geo']:+.2f}")
            lines.append(f"     dose own      {' '.join(f'{x:+.2f}' for x in o_med)}  rand|max| {rmax:.2f}  sham {dres['sham']:+.3f}")
            res["dose"][T] = dres
            ab = {}
            for f in abl_fr:
                g = lambda key: float(np.median([r[key] for r in U]))  # noqa: E731
                rk = {kind: float(np.median([np.median([r[f"{kind}:rand{j}|{f}"] for j in range(3)]) for r in U]))
                      for kind in ("abl1", "ablk")}
                a = dict(mid=g(f"mid|{f}"), rand1=rk["abl1"], randk=rk["ablk"])
                for s in ("own", "maxmin", "firstsec"):
                    if f"abl1:{s}|{f}" in U[0]:
                        a[f"{s}_1"] = g(f"abl1:{s}|{f}"); a[f"{s}_k"] = g(f"ablk:{s}|{f}")
                ab[f] = a
                lines.append(f"     abl@{f} " + " ".join(f"{k} {v:.2f}" for k, v in a.items()))
            res["ablation"][T] = ab
        # neutral rule
        N = d["neutral"]
        nf = sorted({k.split("|")[1] for r in N for k in r if k.startswith("sham|")})
        for f in nf:
            nal = sorted({float(k.split("|")[2]) for r in N for k in r if k.count("|") == 2 and k.startswith("maxmin|")})
            srcs = sorted({k.split("|")[0] for r in N for k in r if k.count("|") == 2})
            nres = dict(baseline_p_larger=float(np.mean([r["D"] > 0 for r in N])), n=len(N), src={}, alphas=nal)
            sgn = np.array([1 if r["first_larger"] else -1 for r in N])
            for s in srcs:
                dl = np.array([[r[f"{s}|{f}|{a:g}"] - r[f"sham|{f}"] for a in nal] for r in N])
                nres["src"][s] = dict(size_shift=np.mean(dl, 0).tolist(), pos_shift=np.mean(dl * sgn[:, None], 0).tolist())
            rs = [k for k in srcs if k.startswith("rand")]
            nres["rand_max_size"] = float(max(np.max(np.abs(nres["src"][k]["size_shift"])) for k in rs))
            nres["rand_max_pos"] = float(max(np.max(np.abs(nres["src"][k]["pos_shift"])) for k in rs))
            res["neutral"][f] = nres
            lines.append(f"  neutral@{f} n={len(N)} baseline P(larger) {nres['baseline_p_larger']:.2f}; alphas {nal}")
            for s in srcs:
                lines.append(f"     {s:8s} size {' '.join(f'{x:+.2f}' for x in nres['src'][s]['size_shift'])}"
                             f" | pos {' '.join(f'{x:+.2f}' for x in nres['src'][s]['pos_shift'])}")
        out[m] = res
    out["tests"] = tests(out, lines)
    json.dump(out, open(os.path.join(run, "score.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    open(os.path.join(run, "score.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def tests(out, lines):
    """Pre-registered tests T1-T4 (FINDINGS 'Pre-registration: CC-1')."""
    ms = [m for m in out if m != "tests"]
    t = {}

    def comp(m, T):
        return out[m]["competent"].get(T, {}).get("ok", False)

    def drop(m, T, s, f="0.75"):
        a = out[m]["ablation"][T][f]
        return (a["randk"] - a[f"{s}_k"])
    # T1 shared direction: maxmin -> mm2 and maxmin -> an_big are rescaled copies
    r = [(m, T, out[m]["dose"][T]["src"]["maxmin"]["rescale"] is not None)
         for m in ms for T in ("mm2", "an_big") if comp(m, T) and "maxmin" in out[m]["dose"][T]["src"]]
    t["T1"] = dict(cells=r, met=len(r) >= 2 and np.mean([x[2] for x in r]) >= 2 / 3)
    # T2 own-code necessity at the locus
    r = [(m, T, drop(m, T, "own")) for m in ms for T in SIZE + POS if comp(m, T)]
    t["T2"] = dict(cells=r, frac_ge_0_2=float(np.mean([x[2] >= 0.2 for x in r])) if r else None)
    # T3 double dissociation
    dd = {}
    for m in ms:
        # readable targets only: own-code ablation must reach (T2 >= 0.2), as pre-registered for CC-1
        sz = [T for T in ("mm2", "an_big") if comp(m, T) and drop(m, T, "own") >= 0.2]
        ps = [T for T in ("fs2", "nm_first") if comp(m, T) and drop(m, T, "own") >= 0.2]
        if not sz or not ps:
            continue
        a = all(drop(m, T, "maxmin") >= 0.2 for T in sz) and all(drop(m, T, "maxmin") <= SPARE for T in ps)
        b = all(drop(m, T, "firstsec") >= 0.2 for T in ps) and all(drop(m, T, "firstsec") <= SPARE for T in sz)
        dd[m] = dict(size_half=bool(a), pos_half=bool(b))
    t["T3_spare_bound"] = SPARE
    t["T3"] = dict(per_model=dd, double=sum(v["size_half"] and v["pos_half"] for v in dd.values()),
                   one_way=sum(v["size_half"] != v["pos_half"] for v in dd.values()), n=len(dd))
    # T4 neutral rule: size code moves larger-vs-smaller at alpha 1 beyond 2x rand, positive sign
    r = {}
    for m in ms:
        n = out[m]["neutral"].get("0.75")
        if not n:
            continue
        i1 = n["alphas"].index(1.0)
        rm = max(abs(n["src"][k]["size_shift"][i1]) for k in n["src"] if k.startswith("rand"))  # same alpha (clarified before the real run)
        r[m] = dict(maxmin=n["src"]["maxmin"]["size_shift"][i1], mm2=n["src"]["mm2"]["size_shift"][i1], rand_max=rm,
                    acts=bool(n["src"]["maxmin"]["size_shift"][i1] > max(2 * rm, 0.3) and n["src"]["mm2"]["size_shift"][i1] > max(2 * rm, 0.3)),
                    pos_firstsec=n["src"]["firstsec"]["pos_shift"][i1], pos_rand_max=n["rand_max_pos"])
    t["T4"] = dict(per_model=r, acts=sum(v["acts"] for v in r.values()), n=len(r))
    if SPARE == 0.10:  # H-074 verdict (confirmatory)
        dd, n4 = t["T3"]["per_model"], t["T4"]["per_model"]
        c1 = sum(v["size_half"] for v in dd.values()) >= 2
        c2 = sum(v["pos_half"] for v in dd.values()) >= 2
        c3 = sum(v["acts"] for v in n4.values()) >= 2
        kill = (sum(not v["size_half"] and not v["pos_half"] for v in dd.values()) >= 2
                or sum(v["maxmin"] <= v["rand_max"] and v["mm2"] <= v["rand_max"] for v in n4.values()) >= 2)
        t["H-074"] = dict(C1=c1, C2=c2, C3=c3, kill=kill,
                          verdict="killed" if kill else ("confirmed" if c1 and c2 and c3 else "partial"))
    lines.append("== tests")
    for k, v in t.items():
        lines.append(f"  {k}: {json.dumps(v, default=str)}")
    return t


if __name__ == "__main__":
    main()
