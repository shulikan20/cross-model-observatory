"""E1 scorer (FINDINGS 2026-12-17 pre-registration). Statistic per cell as in H-025: (E(a1) - E(shuffled)) / (own_P - own_Q),
|own_P - own_Q| >= 0.5. Groups: self (bank identity), trained cross-model task, task_lopo, task_m1 (matched-size control),
bank. Ratio lopo/task on the same rows; reading (a) >= 0.5, (b) <= 0.2, else intermediate.
    python3 experiments/p2_e1_h025_score.py runs/p2-e1-h025-lopo"""
import glob, json, sys
import numpy as np

run = sys.argv[1]
g, paired, m1pair = {}, [], []
for p in sorted(glob.glob(f"{run}/B_*.json")):
    R = json.load(open(p)); B = R["B"]
    for r in R["rows"]:
        d = r["own_P"] - r["own_Q"]
        if abs(d) < 0.5:
            continue
        st = {}
        for k, c in r["cells"].items():
            pa = k.split("|"); A = pa[0]; mk = pa[2] if len(pa) > 2 else "bank"
            v = (c["a1.0"] - c["shuffled"]) / d
            grp = "self" if A == B else mk
            g.setdefault(grp, []).append(v); st[(A, mk)] = v
            if A != B:
                g.setdefault(f"noise_{mk}", []).append((c["noise"] - r["own_Q"]) / d)
        for A in {a for a, _ in st}:
            if (A, "task") in st and (A, "task_lopo") in st:
                paired.append((st[(A, "task")], st[(A, "task_lopo")], B, A, r["pair"]))
            if (A, "task") in st and (A, "task_m1") in st:
                m1pair.append((st[(A, "task")], st[(A, "task_m1")]))
out = {k: dict(mean=float(np.mean(v)), n=len(v)) for k, v in sorted(g.items())}
P = np.array([(a, b) for a, b, *_ in paired]); rng = np.random.default_rng(0)
bs = [P[i, 1].mean() / P[i, 0].mean() for i in (rng.integers(0, len(P), len(P)) for _ in range(2000))]
ratio = float(P[:, 1].mean() / P[:, 0].mean())
out["paired"] = dict(n=len(P), task=float(P[:, 0].mean()), lopo=float(P[:, 1].mean()), ratio=ratio,
                     ratio_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
M = np.array(m1pair)
out["m1_control"] = dict(n=len(M), task=float(M[:, 0].mean()), m1=float(M[:, 1].mean()), ratio=float(M[:, 1].mean() / M[:, 0].mean())) if len(M) else None
byp = {}
for a, b, B, A, pk in paired:
    byp.setdefault(pk, []).append((a, b))
out["by_pair"] = {k: dict(task=float(np.mean([x for x, _ in v])), lopo=float(np.mean([y for _, y in v])), n=len(v)) for k, v in byp.items()}
out["reading"] = "(a) shared answer geometry" if ratio >= 0.5 else ("(b) label lookup" if ratio <= 0.2 else "intermediate")
print(json.dumps(out, indent=1)); open(f"{run}/score.json", "w").write(json.dumps(out, indent=1))
