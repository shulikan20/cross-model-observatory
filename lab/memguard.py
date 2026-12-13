"""Memory guard (added 2026-12-13 after the G4 leak: 17 GB on the Mac, noticed only after ~45 min).

Started automatically by lab.runs.Logger (once per process). A daemon thread measures the process footprint every
`every` seconds:
  macOS : `top -l 1 -pid PID -stats mem` (the footprint, which includes MPS/unified memory; plain RSS hid the leak)
  Linux : VmRSS from /proc/self/status
It writes a "[mem]" line to the run log every `log_every` seconds, and when the footprint exceeds the limit it logs
the reason and exits the process with code 86 (the worker marks the job failed; nothing is half-written because
results go through lab.runs.dump). Growth is visible in any smoke run's log.

Limit: env LAB_MEM_LIMIT_GB (default 11 on macOS, 12 on Linux). LAB_MEM_GUARD=0 disables it.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time

_started = False


def footprint_gb(pid: int | None = None) -> float | None:
    pid = pid or os.getpid()
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["top", "-l", "1", "-pid", str(pid), "-stats", "mem"], capture_output=True,
                                 text=True, timeout=20).stdout.strip().splitlines()
            m = re.match(r"^\s*([\d.]+)([BKMG])\+?\s*$", out[-1]) if out else None
            if not m:
                return None
            return float(m.group(1)) * {"B": 1e-9, "K": 1e-6, "M": 1e-3, "G": 1.0}[m.group(2)]
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1e6
    except Exception:
        return None
    return None


def start(log, limit_gb: float | None = None, every: int = 30, log_every: int = 120):
    global _started
    if _started or os.environ.get("LAB_MEM_GUARD", "1") == "0":
        return
    _started = True
    limit = limit_gb or float(os.environ.get("LAB_MEM_LIMIT_GB", 11 if sys.platform == "darwin" else 12))

    def run():
        last_log, first = 0.0, None
        while True:
            gb = footprint_gb()
            if gb is not None:
                first = first if first is not None else gb
                if time.time() - last_log >= log_every:
                    log(f"[mem] footprint {gb:.1f} GB (first {first:.1f}, limit {limit:.1f})"); last_log = time.time()
                if gb > limit:
                    log(f"[mem] ABORT: footprint {gb:.1f} GB > limit {limit:.1f} GB (set LAB_MEM_LIMIT_GB to change)")
                    os._exit(86)
            time.sleep(every)
    threading.Thread(target=run, daemon=True, name="memguard").start()
