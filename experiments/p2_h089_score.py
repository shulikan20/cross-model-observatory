"""H-089 test (FINDINGS 2026-12-16 pre-registration): across unseen PolyPythia seeds (finals only), Spearman rho between
mid-depth (0.5) full-patch dependence and depth-0.75 identity M1; and between read-out dependence and behaviour M4.
    python3 experiments/p2_h089_score.py"""
import json, os, glob, sys
import numpy as np
from scipy.stats import spearmanr
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, sys.argv[1] if len(sys.argv) > 1 else "runs/p2-h089")  # arg: D-054 fp32 audit
SEEDS = [f"pythia160m-s{k}" for k in range(5, 10)] + [f"pythia410m-s{k}" for k in range(3, 10)]
rows = []
for b in SEEDS:
    f = os.path.join(RUN, f"{b}.test.json")
    if not os.path.exists(f):
        continue
    R = json.load(open(f)); L = R["layers"]
    dep = R["M5"][str(L[2])]["full"][0]
    rows.append(dict(model=b, readout_dep_d05=dep, M1_d075=R["M1"][3], M4=R["M4"]))
x = np.array([r["readout_dep_d05"] for r in rows]); y = np.array([r["M1_d075"] for r in rows]); z = np.array([r["M4"] for r in rows])
r1 = spearmanr(x, y).correlation; r2 = spearmanr(x, z).correlation
out = dict(n=len(rows), rows=rows, rho_dep_identity=float(r1), rho_dep_behaviour=float(r2),
           P1_met=bool(r1 > 0.5), P2_met=bool(abs(r2) < 0.3), kill=bool(r1 <= 0.2),
           spread_readout_dep=[float(x.min()), float(x.max())])
txt = json.dumps(out, indent=1); open(os.path.join(RUN, "score.txt"), "w").write(txt); print(txt)
