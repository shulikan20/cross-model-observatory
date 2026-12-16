"""Score E3 against its pre-registration (FINDINGS 2026-12-16). python3 experiments/p2_e3_score.py"""
import json, os, glob
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, "runs/p2-e3")
STEPS = [0, 128, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000]


def load(size):
    out = {}
    for s in STEPS:
        f = os.path.join(RUN, (f"{size}_step{s}" if s != 143000 else size) + ".test.json")
        if os.path.exists(f):
            out[s] = json.load(open(f))
    return out


def first(steps, vals, thr):
    for s, v in zip(steps, vals):
        if v >= thr:
            return s
    return None


def score(size):
    R = load(size)
    assert set(R) == set(STEPS), f"{size}: missing {set(STEPS) - set(R)}"
    s0, fin = R[0], R[143000]
    L = fin["layers"]; Lmax = L[-1]
    i25 = L.index(min(L, key=lambda l: abs(l - 0.25 * Lmax)))
    early = [i for i, l in enumerate(L) if l <= 0.5 * Lmax]
    res = {}
    res["P1"] = bool(s0["M1"][0] >= 0.9 and s0["M1"][i25] >= 0.9)
    res["P2"] = bool(max(s0["M2"]) <= 0.2 and fin["M2"][i25] >= 0.6)
    fm = [max(R[s]["M2"][i] for i in early) for s in STEPS]
    bm = [R[s]["M4"] for s in STEPS]
    t_f = first(STEPS, fm, 0.5 * fm[-1]); t_b = first(STEPS, bm, 0.5 * bm[-1])
    res["t_format"], res["t_behaviour"] = t_f, t_b
    res["P3"] = bool(t_f is not None and t_b is not None and t_f <= t_b)
    m5 = fin["M5"][str(L[i25])]
    d, r, fu = m5["dir"][0], m5["rand"][0], m5["full"][0]
    res["M5_final_d25"] = dict(dir=d, rand=r, full=fu)
    res["P4"] = bool(d >= 0.1 and d >= 3 * abs(r) and d / fu <= 0.5)
    lo = first(STEPS, bm, 0.25 * bm[-1]); hi = first(STEPS, bm, 0.75 * bm[-1])
    res["P5"] = bool(lo is not None and hi is not None and STEPS.index(hi) - STEPS.index(lo) <= 2)
    res["kill"] = bool(s0["M1"][0] < 0.5 or max(s0["M2"]) >= 0.5)
    res["curves"] = dict(steps=STEPS, format_max_early=[round(x, 3) for x in fm], behaviour=[round(x, 3) for x in bm],
                         M2_embedding=[round(R[s]["M2"][0], 3) for s in STEPS],
                         M1_last=[round(R[s]["M1"][-1], 3) for s in STEPS],
                         M5_dir_d25=[(round(R[s]["M5"][str(L[i25])]["dir"][0], 2) if str(L[i25]) in R[s]["M5"] else None) for s in STEPS])
    return res


if __name__ == "__main__":
    out = {size: score(size) for size in ("pythia160m", "pythia410m")}
    txt = json.dumps(out, indent=1)
    open(os.path.join(RUN, "score.txt"), "w").write(txt)
    print(txt)
