"""Train the organism seeds of an ORG-2-style config in parallel (identical to the serial training in
experiments/p2_org2.py: same seeds, same settings, threads=1 per process; verified bit-identical for A0 on 2026-12-15).
Usage: python3 scripts/train_organisms.py configs/p2_org4_w1.yaml [--procs 8]
Writes runs/<name>/<cond><seed>.pt, skipping files that exist."""
import argparse
import os
import sys
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)


def job(args):
    cfg_path, cond, s = args
    import torch
    import yaml
    from lab.organisms import World, train
    cfg = yaml.safe_load(open(cfg_path))
    torch.set_num_threads(cfg.get("threads", 1))
    out = os.path.join(ROOT, "runs", cfg["name"], f"{cond}{s}.pt")
    if os.path.exists(out):
        return f"{cond}{s} exists"
    w = World(n=cfg["n_entities"], seed=cfg["world_seed"])
    m = train(w, cond, 1000 * s + (0 if cond == "A" else 1), steps=cfg["steps"], d=cfg["d"], layers=cfg["layers"], wd=cfg["wd"])
    torch.save(m.state_dict(), out + ".tmp"); os.replace(out + ".tmp", out)
    return f"{cond}{s} trained"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(a.config))
    os.makedirs(os.path.join(ROOT, "runs", cfg["name"]), exist_ok=True)
    jobs = [(a.config, c, s) for s in range(cfg["seeds"]) for c in ("A", "B")]
    with Pool(a.procs) as p:
        for r in p.imap_unordered(job, jobs):
            print(r, flush=True)
