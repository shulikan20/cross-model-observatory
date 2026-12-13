"""Score competition v2 (FINDINGS 2026-12-13 15:35 expectations V1-V3; written before results).
Medians over (rule, pair, donor) cells per family x self/cross x f; additive/random conditions only over cells with
answer-mass drop dm <= 1 nat. 95% CIs by bootstrap over rules' pair clusters (resampling rule-pair keys)."""
import glob, json, sys
from collections import defaultdict
import numpy as np
import warnings; warnings.filterwarnings("ignore", category=RuntimeWarning)

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-compete-v2"
MEAS = ["rep_conf", "rep_comp", "add_conf", "add_proj", "add_orth", "rnd_a1"]
V3 = ["add_ownN", "add_proj_x2", "add_proj_x4", "add_conf_h", "add_orth_x2"]
rows = defaultdict(list)          # (fam, kind, f) -> list of (cluster, {meas: value or nan})
for path in glob.glob(run + "/B_*.json"):
    d = json.load(open(path)); B = d["B"]
    for row in d["rows"]:
        if not row.get("used"):
            continue
        fam = row["key"].split("/")[0]
        for cell, c in row["cells"].items():
            A, f = cell.split("|"); kind = "self" if A == B else "cross"
            vals = {}
            for m in MEAS + V3:
                if m not in c:
                    continue
                ok = m.startswith("rep") or c.get(m + "_dm", 0.0) <= 1.0
                vals[m] = c[m] if ok else float("nan")
            rows[(fam, kind, f)].append((row["key"], vals))

rng = np.random.default_rng(0)
def stat(cells, fn, B=2000):
    keys = sorted({k for k, _ in cells}); by = defaultdict(list)
    for k, v in cells:
        by[k].append(v)
    def est(ks):
        vs = [v for k in ks for v in by[k]]; return fn(vs)
    pt = est(keys); bs = [est(list(rng.choice(keys, len(keys)))) for _ in range(B)]
    bs = np.array([b for b in bs if np.isfinite(b)])
    return pt, (np.percentile(bs, 2.5), np.percentile(bs, 97.5)) if len(bs) else (np.nan, np.nan)
med = lambda m: (lambda vs: float(np.nanmedian([v.get(m, np.nan) for v in vs])) if vs else np.nan)
dmg = lambda m: (lambda vs: float(np.mean([np.isnan(v.get(m, np.nan)) for v in vs])))
def dmed(a, b):
    return lambda vs: float(np.nanmedian([v.get(a, np.nan) - v.get(b, np.nan) for v in vs]))

out = {}
for key in sorted(rows):
    cells = rows[key]; print(f"\n{key[0]} {key[1]} f{key[2]}  n_cells={len(cells)} rules={len({k for k,_ in cells})}")
    for m in MEAS + [x for x in V3 if any(x in v for _, v in cells)]:
        pt, ci = stat(cells, med(m)); dm = dmg(m)([v for _, v in cells])
        out["|".join(key + (m,))] = [pt, *ci]
        print(f"  {m:9s} {pt:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]  excluded(damage) {100*dm:.0f}%")
    pt, ci = stat(cells, dmed("add_conf", "add_proj")); out["|".join(key + ("conf-proj",))] = [pt, *ci]
    print(f"  add_conf-add_proj (paired) {pt:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]")
g = lambda *k: out.get("|".join(k), [np.nan] * 3)
print("\n=== Pre-registered (operator, cross) ===")
for f in ("0.25", "0.5"):
    v1 = g("operator", "cross", f, "rep_comp"); v2 = g("operator", "cross", f, "conf-proj"); v3 = g("operator", "cross", f, "add_orth")
    ac, ap, rn = (g("operator", "cross", f, m)[0] for m in ("add_conf", "add_proj", "rnd_a1"))
    print(f"f{f}: V1 rep_comp {v1[0]:.3f} (>=0.85) {'MET' if v1[0] >= 0.85 else 'not met'}")
    print(f"f{f}: V2 |conf-proj| {abs(v2[0]):.3f} (<=0.15) {'MET' if abs(v2[0]) <= 0.15 else 'not met'}  signed {v2[0]:+.3f}")
    print(f"f{f}: V3 |orth-1| {abs(v3[0]-1):.3f} (<=0.15) {'MET' if abs(v3[0]-1) <= 0.15 else 'not met'}")
    opp = v2[0] >= 0.15 and v3[0] >= 1.1; shared = v2[0] < -0.15; ineff = min(ac, ap, rn) >= 0.85
    print(f"f{f}: reading: opposition={opp} orthogonal-carries-rule={shared} ineffective={ineff}")
if any(k.endswith("|add_ownN") for k in out):
    print("\n=== v3 (operator, cross; FINDINGS competition v3 expectations) ===")
    for f in ("0.25", "0.5"):
        own, conf = g("operator", "cross", f, "add_ownN")[0], g("operator", "cross", f, "add_conf")[0]
        px = [g("operator", "cross", f, m)[0] for m in ("add_proj", "add_proj_x2", "add_proj_x4")]
        print(f"f{f}: add_ownN {own:.3f} vs add_conf {conf:.3f}: (a) subspace {'SUPPORTED' if own - conf >= 0.15 else 'not'}; "
              f"(b) own direction at foreign norm switches at least as much {'YES' if own <= conf + 0.05 else 'no'}; "
              f"proj dose x1/x2/x4 {px[0]:.2f}/{px[1]:.2f}/{px[2]:.2f}; conf x0.5 {g('operator','cross',f,'add_conf_h')[0]:.2f}; orth x2 {g('operator','cross',f,'add_orth_x2')[0]:.2f}")
json.dump(out, open(run + "/summary_v2.json", "w"), indent=1)
