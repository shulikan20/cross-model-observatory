"""One-line progress summary of the M1 run: stage, % done, ETA, liveness."""
import numpy as np
import glob, os, re, subprocess, sys, time, datetime
RUN = sys.argv[1] if len(sys.argv) > 1 else "runs/2026-12-11_m1-platos-key-v3"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
run = os.path.join(ROOT, RUN)
log = os.path.join(run, "log.txt")
lines = open(log).read().splitlines() if os.path.exists(log) else []
procs = subprocess.run(["pgrep", "-af", "experiments\\."], capture_output=True, text=True).stdout.strip().splitlines()
procs = [p for p in procs if "pgrep" not in p and "status.py" not in p]
age = time.time() - os.path.getmtime(log) if os.path.exists(log) else -1
# work units: per stage, files present / expected (4 models -> 12 pairs)
units = {"sweep": (len(glob.glob(f"{run}/sweep/*__*.json")), 16),
         "test": (len(glob.glob(f"{run}/test/*.json")), 12),
         "extras": (len(glob.glob(f"{run}/extras/*.json")), 12)}
# rough relative cost of each stage (hours on this CPU)
cost = {"sweep": 6.0, "test": 0.7, "extras": 1.2}
done_h = sum(cost[s] * d / n for s, (d, n) in units.items())
tot_h = sum(cost.values())
# ETA: pairs into qwen3b cost ~2.5x; self-swap curves ~0.2 pair
pairs = [os.path.basename(f)[:-5] for f in glob.glob(f"{run}/sweep/*__*.json") if "selfswap" not in f]
w = lambda k: 2.5 if k.endswith("qwen3b") else 1.0  # noqa: E731
ms = ["qwen1.5b", "smollm1.7b", "olmo1b", "qwen3b"]
allp = [f"{a}__{b}" for b in ms for a in ms if a != b]
done_w = sum(w(k) for k in pairs); tot_w = sum(w(k) for k in allp)
eta = ""
durs = [(re.search(r"\] (\S+)->(\S+):", l), int(re.search(r"\((\d+)s\)$", l).group(1))) for l in lines
        if "[sweep]" in l and "->" in l and re.search(r"\((\d+)s\)$", l)]
if durs:
    per_w = np.mean([d / w(m.group(2)) for m, d in durs])  # seconds per unit weight
    rem = per_w * (tot_w - done_w) / 3600
    eta = f"; sweep {100*done_w/tot_w:.0f}% (weighted), ETA ~{rem:.1f} h; M1 ETA ~{rem + cost['test'] + cost['extras']:.1f} h"
status = "RUNNING" if procs else "NO PROCESS"
stale = " (LOG STALE >15min!)" if procs and age > 900 else ""
print(f"[status {datetime.datetime.now():%H:%M}] {status}{stale}; M1 {100*done_h/tot_h:.0f}% "
      + ", ".join(f"{s} {d}/{n}" for s, (d, n) in units.items()) + eta
      + f"; last log: {lines[-1][:110] if lines else '-'}", flush=True)
