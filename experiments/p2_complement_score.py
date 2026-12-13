"""Score Block C1 (definitions fixed before results; FINDINGS 2026-12-13 Block C1 expectations).
Per world: AI_c = mean over twins of [m_c(matched) - m_c(mismatched)]. Per B: mean over worlds, 95% bootstrap CI over
worlds (2000, seed 0); E_c = AI_c / AI_oracle (ratio of means, same resamples)."""
import glob, json, os, sys
from collections import defaultdict
import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "runs/p2-complement"
rng = np.random.default_rng(0); out = {}
for path in sorted(glob.glob(run + "/B_*.json")):
    B = os.path.basename(path)[2:-5]; rows = json.load(open(path))
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for c, v in r["m"].items():
            per[c][r["world"]].append(v if r["match"] else -v)
    conds = list(per); worlds = sorted(per["oracle"])
    AI = {c: np.array([np.sum(per[c][w]) / 2 for w in worlds]) for c in conds}   # 2 twins: (m_match - m_mismatch) summed / 2
    idx = rng.integers(0, len(worlds), (2000, len(worlds)))
    print(f"\nB={B}  worlds={len(worlds)}  AI_oracle={AI['oracle'].mean():.3f} [{np.percentile(AI['oracle'][idx].mean(1), 2.5):.3f},{np.percentile(AI['oracle'][idx].mean(1), 97.5):.3f}]")
    out[B] = {}
    for c in conds:
        e = AI[c].mean() / AI["oracle"].mean(); eb = AI[c][idx].mean(1) / AI["oracle"][idx].mean(1)
        out[B][c] = dict(AI=float(AI[c].mean()), E=float(e), ci=[float(np.percentile(eb, 2.5)), float(np.percentile(eb, 97.5))])
        print(f"  {c:16s} AI {AI[c].mean():+.3f}  E {e:+.2f} [{out[B][c]['ci'][0]:+.2f},{out[B][c]['ci'][1]:+.2f}]")
for B, o in out.items():
    ms = [o[c]["E"] for c in o if c.startswith("msg_")]
    print(f"{B}: C1a text E {o['text']['E']:.2f} (>=0.7)  C1b |a_alone| {abs(o['a_alone']['E']):.2f} |b_alone| {abs(o['b_alone']['E']):.2f} (<=0.1)"
          f"  C1c |struct-text| {abs(o['struct']['E'] - o['text']['E']):.2f} (<=0.2)  C1d text - mean(msg) {o['text']['E'] - np.mean(ms):+.2f} (>=0.2)  sham {o['sham']['E']:+.2f}")
json.dump(out, open(run + "/summary.json", "w"), indent=1)
