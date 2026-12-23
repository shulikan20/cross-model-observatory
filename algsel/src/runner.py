"""Run a grid of parity_race configs in parallel; one JSON per run under runs/<name>/raw/."""
import argparse, json, os, itertools, subprocess, sys, time, hashlib, platform
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
import importlib

def key(cfg): return hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]

def bundle_clash(cfg):
    """Keys that two bundles set to different values."""
    seen, bad = {}, set()
    for k in [k for k in cfg if k.endswith("_bundle")]:
        for q, v in cfg[k].items():
            if q in seen and seen[q] != v: bad.add(q)
            seen[q] = v
    return sorted(bad)

def job(args):
    cfg, out = args
    if os.path.exists(out): return out
    r = importlib.import_module(cfg.get("module", "parity_race")).run(cfg); json.dump(r, open(out + ".tmp", "w")); os.replace(out + ".tmp", out); return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("grid"); ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args(); G = json.load(open(a.grid))
    name = G["name"]; base = G["base"]; axes = G["axes"]
    d = f"runs/{name}"; os.makedirs(d + "/raw", exist_ok=True)
    meta = {"grid": G, "git": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "python": platform.python_version(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    meta["pip_freeze"] = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()
    json.dump(meta, open(d + "/meta.json", "w"), indent=1)
    jobs = []
    for sub in G.get("grid", [{}]):   # optional union of sub-grids, each crossed with the common axes
        ax = dict(sub); ax.update(axes)
        for vals in itertools.product(*ax.values()):
            cfg = dict(base); cfg.update(dict(zip(ax.keys(), vals)))
            clash = bundle_clash(cfg)
            if clash: sys.exit(f"bundles disagree on {clash}: one would silently overwrite the other (LOG 2026-12-23, E15)")
            for kb in [k for k in cfg if k.endswith("_bundle")]: cfg.update(cfg.pop(kb))   # axis value that sets several keys together
            jobs.append((cfg, f"{d}/raw/{key(cfg)}.json"))
    t0 = time.time()
    with Pool(a.procs) as p:
        for i, _ in enumerate(p.imap_unordered(job, jobs)):
            if (i + 1) % 20 == 0: print(f"{i+1}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    print("done", len(jobs), f"{time.time()-t0:.0f}s")
