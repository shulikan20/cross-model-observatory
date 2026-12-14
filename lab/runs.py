"""Run directories: config, git commit, pip freeze, logging."""
from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def git_commit() -> str:
    try:
        h = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True).strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def per_machine(path: str) -> str:
    """D-038 (2026-12-14): files every run appends to (log, git_commit, pip_freeze) get a '.mac' suffix on macOS, so the
    cloud and the Mac never edit the same file and git merges cannot conflict on them."""
    if sys.platform != "darwin":
        return path
    root, ext = os.path.splitext(path)
    return f"{root}.mac{ext}"


def make_run_dir(cfg: dict, run_dir: str | None = None) -> str:
    if run_dir is None:
        date = cfg.get("date") or datetime.date.today().isoformat()
        run_dir = os.path.join(ROOT, "runs", f"{date}_{cfg['name']}")
    os.makedirs(os.path.join(run_dir, "plots"), exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    with open(per_machine(os.path.join(run_dir, "git_commit.txt")), "a") as f:
        f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} {git_commit()} argv={' '.join(sys.argv)}\n")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    with open(per_machine(os.path.join(run_dir, "pip_freeze.txt")), "w") as f:
        f.write(freeze)
    try:  # experiment registry (lab.db); a registry failure never stops a run
        from .registry import register_run
        register_run(run_dir, cfg)
    except Exception as e:  # noqa: BLE001
        print(f"[registry] not recorded: {e}", flush=True)
    return run_dir


class Logger:
    def __init__(self, path, memguard=True):
        self.path = per_machine(path)
        if memguard:  # 2026-12-13: every experiment logs its memory footprint and aborts past a limit
            from lab import memguard as _mg
            _mg.start(self)

    def __call__(self, *msg):
        line = f"{datetime.datetime.now().strftime('%H:%M:%S')} " + " ".join(str(m) for m in msg)
        print(line, flush=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")


def dump(obj, path):
    """Atomic write: a process killed mid-write never leaves a truncated file that a resume would trust."""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_default)
    os.replace(tmp, path)


def _default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))
