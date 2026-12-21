"""P5 scale-mechanism analysis: parity time from switch (post=A), per condition, with output-weight norms."""
import json, glob, sys, collections, numpy as np
name = sys.argv[1] if len(sys.argv) > 1 else "P5_scale_mechanism"
D = collections.defaultdict(list)
for f in glob.glob(f"runs/{name}/raw/*.json"):
    r = json.load(open(f)); c = r["cfg"]; p = c.get("pre") or {"cond": "-", "steps": 0}; k = p["steps"]
    T = next((l["step"] for l in r["log"] if l["step"] >= k and l["accA0"] >= 0.9), float("inf")) - k
    a = r["norms"].get("after_reset", r["norms"].get("switch", r["norms"]["init"]))["a"]
    lab = f"pre={p['cond']}{k:<5} reset={str(c.get('reset_after_pre')):6s} scale={c.get('out_scale', 1)}"
    D[(c["width"], lab)].append((T, a))
rng = np.random.default_rng(0)
for w in sorted({k[0] for k in D}):
    base = np.median([t for t, _ in D[(w, "pre=-0     reset=None   scale=1")]])
    print(f"--- width {w}: baseline median T = {base:.0f}")
    for key in sorted(k for k in D if k[0] == w):
        T = np.array([t for t, _ in D[key]]); A = np.array([a for _, a in D[key]])
        bs = [np.median(rng.choice(T, len(T))) for _ in range(2000)]
        print(f"  {key[1]}  n={len(T)}  median T {np.median(T):6.0f} [{np.percentile(bs,2.5):.0f},{np.percentile(bs,97.5):.0f}]  speed-up x{base/np.median(T):.2f}   |a| at switch {np.median(A):.2f}")
