"""Pre-registered E7 analysis (docs/04h_protocol_E7.md)."""
import json, glob, collections, numpy as np
rng = np.random.default_rng(0)
def boot(x, fn=np.median, nb=10000):
    x = np.asarray(x); return float(fn(x)), *np.percentile([fn(rng.choice(x, len(x))) for _ in range(nb)], [2.5, 97.5]).tolist()
D = collections.defaultdict(list)
for f in glob.glob("runs/E7_margin/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; F = r["final"]; p = F["prefA"]; t = max(p, 1 - p)
    D[(c["opt"], c["lin"]["alpha"])].append((p, (F["best_threshold_acc"] - t) / (1 - t) if t < 1 else np.nan, F["prefA_by_decile"]))
P1 = []; med = {}
for k in sorted(D):
    p = np.array([x[0] for x in D[k]]); e = np.array([x[1] for x in D[k]]); e = e[np.isfinite(e)]
    mp = float(np.median(p)); med[k] = p; mix = 0.1 < mp < 0.9
    eb = boot(e) if len(e) else (np.nan,) * 3
    if mix: P1.append((k, eb))
    print(f"{k}: n={len(p)} median prefA {mp:.2f} {'(mixture)' if mix else ''} | E {eb[0]:.3f} [{eb[1]:.3f},{eb[2]:.3f}] | prefA by |u.z| decile {np.round(np.median([x[2] for x in D[k]],0),2).tolist()}")
p1 = all(eb[0] >= 0.85 and eb[1] > 0.80 for _, eb in P1); fal = any(eb[2] < 0.80 for _, eb in P1)
def diff(a, b): return boot(np.r_[a, b], lambda x: 0) if False else None
def ddiff(a, b, nb=10000):
    d = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(nb)]
    return float(np.median(a) - np.median(b)), *np.percentile(d, [2.5, 97.5]).tolist()
d12 = ddiff(med[("adam", 0.1)], med[("adam", 0.2)]); d23 = ddiff(med[("adam", 0.2)], med[("adam", 0.3)])
p2 = d12[1] > 0 and d23[1] > 0
p3 = np.median(med[("sgd", 0.1)]) > 0.9 and 0.1 < np.median(med[("sgd", 0.3)]) < 0.9
print(f"\nP1 (H7): {'confirmed' if p1 else 'falsified' if fal else 'inconclusive'} over {len(P1)} mixture cells")
print(f"P2 Adam plateau ordering: d(0.1-0.2) {d12[0]:+.3f} [{d12[1]:+.3f},{d12[2]:+.3f}], d(0.2-0.3) {d23[0]:+.3f} [{d23[1]:+.3f},{d23[2]:+.3f}] -> {'supported' if p2 else 'not supported'}")
print(f"P3 SGD takeover at weak cue / mixture at strong cue: {'supported' if p3 else 'not supported'}")
