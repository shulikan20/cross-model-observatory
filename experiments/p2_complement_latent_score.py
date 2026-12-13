"""Score Block C2 (FINDINGS 2026-12-13 C2 expectations Q1-Q3; definitions fixed there).
E_x = mean_w(M_x - M_mis) / mean_w(M_txt - M_mis) per B and f (worlds x twins); bootstrap over worlds (2000, seed 0).
Pre-registered measures use the SUFFIX patch (lat_suf, third_suf). The R-only patch (lat, third) is reported as a
secondary, non-registered measure."""
import glob, json, os, sys
from collections import defaultdict
import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-complement-latent"
rng = np.random.default_rng(0); out = {}
for path in sorted(glob.glob(run + "/B_*.json")):
    B = os.path.basename(path)[2:-5]; rows = json.load(open(path))
    for f in sorted({r["f"] for r in rows}):
        R = [r for r in rows if r["f"] == f]; worlds = sorted({r["world"] for r in R})
        idx = rng.integers(0, len(worlds), (2000, len(worlds)))
        def E(fn):
            num = np.array([np.sum([fn(r) - r["m_mis"] for r in R if r["world"] == w]) for w in worlds])
            den = np.array([np.sum([r["m_txt"] - r["m_mis"] for r in R if r["world"] == w]) for w in worlds])
            bs = num[idx].sum(1) / den[idx].sum(1)
            return float(num.sum() / den.sum()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        o = dict(own_R=E(lambda r: r["own_R"]), own_suf=E(lambda r: r["own_suf"]))
        for A in R[0]["cells"]:
            for k in ("lat", "lat_suf", "third", "third_suf", "rot_suf", "noise_suf"):
                o[f"{A}|{k}"] = E(lambda r, A=A, k=k: r["cells"][A][k])
        out[f"{B}|{f}"] = o
json.dump(out, open(run + "/summary.json", "w"), indent=1)
Bs = sorted({k.split("|")[0] for k in out}); fs = sorted({float(k.split("|")[1]) for k in out})
def cross(B, f, k):
    o = out[f"{B}|{f}"]; return float(np.mean([o[f"{A}|{k}"][0] for A in Bs if A != B and f"{A}|{k}" in o]))
print("B           f     self lat_suf | cross lat_suf  third_suf  (lat_suf-third_suf) | cross lat (R-only)  third | own_R own_suf")
for B in Bs:
    for f in fs:
        o = out[f"{B}|{f}"]
        print(f"{B:11s} {f:<5} {o[f'{B}|lat_suf'][0]:+.2f}        | {cross(B,f,'lat_suf'):+.2f}          {cross(B,f,'third_suf'):+.2f}       {cross(B,f,'lat_suf')-cross(B,f,'third_suf'):+.2f}           | {cross(B,f,'lat'):+.2f}               {cross(B,f,'third'):+.2f}  | {o['own_R'][0]:+.2f} {o['own_suf'][0]:+.2f}")
print("\n=== Pre-registered ===")
q1 = [out[f"{B}|{fs[0]}"][f"{B}|lat_suf"][0] >= 0.5 and out[f"{B}|{fs[-1]}"][f"{B}|lat_suf"][0] <= 0.2 for B in Bs]
print(f"Q1 self lat_suf E(f={fs[0]})>=0.5 and E(f={fs[-1]})<=0.2: {sum(q1)}/{len(Bs)} -> {'MET' if sum(q1) >= 3 else 'not met'}")
q2 = []
for B in Bs:
    best = max(fs, key=lambda f: cross(B, f, "lat_suf") - cross(B, f, "third_suf"))
    ok = cross(B, best, "lat_suf") - cross(B, best, "third_suf") >= 0.2 and cross(B, best, "lat_suf") >= 0.3
    q2.append(ok); print(f"  {B}: best f {best}: cross lat_suf {cross(B,best,'lat_suf'):+.2f}, minus third {cross(B,best,'lat_suf')-cross(B,best,'third_suf'):+.2f} -> {ok}")
print(f"Q2: {sum(q2)}/{len(Bs)} -> {'MET' if sum(q2) >= 3 else 'not met'}")
q3 = [all(cross(B, f, "lat_suf") <= out[f"{B}|{f}"][f"{B}|lat_suf"][0] for f in fs) for B in Bs]
print(f"Q3 cross <= self at every f: {sum(q3)}/{len(Bs)} -> {'MET' if sum(q3) >= 3 else 'not met'}")
