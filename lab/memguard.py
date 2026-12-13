"""Memory guard (added 2026-12-13 after the G4 leak: 17 GB on the Mac, noticed only after ~45 min).

Started automatically by lab.runs.Logger (once per process). A daemon thread measures the process footprint every
`every` seconds:
  macOS : `top -l 1 -pid PID -stats mem` (the footprint, which includes MPS/unified memory; plain RSS hid the leak)
  Linux : VmRSS from /proc/self/status
It writes a "[mem]" line to the run log every `log_every` seconds. Growth beyond 1.5x + 2 GB of the footprint
settled after start-up (10 min) logs a WARNING on every check (a leak shows within minutes; the job keeps running).
It never stops a job by default; only a job that sets LAB_MEM_LIMIT_GB is stopped (exit 86) past that limit.
LAB_MEM_GUARD=0 disables it.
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


def total_ram_gb() -> float:
    try:
        if sys.platform == "darwin":
            return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 1e9
        with open("/proc/meminfo") as f:
            return int(f.readline().split()[1]) / 1e6
    except Exception:
        return 16.0


def start(log, limit_gb: float | None = None, every: int = 30, log_every: int = 120, warmup: int = 600):
    """Observe only (user's decision, 2026-12-13): log the footprint, WARN on growth (the leak signature), never
    stop a job unless that job explicitly sets LAB_MEM_LIMIT_GB. Whether to restart is decided by reading the log."""
    global _started
    if _started or os.environ.get("LAB_MEM_GUARD", "1") == "0":
        return
    _started = True
    limit = limit_gb or float(os.environ.get("LAB_MEM_LIMIT_GB", 0) or 0)  # 0 = never stop (observe only)
    t0 = time.time()

    def run():
        last_log, base = 0.0, None
        while True:
            gb = footprint_gb()
            if gb is not None:
                if base is None and time.time() - t0 >= warmup:
                    base = gb  # footprint once start-up (model load, caches) has settled
                grow = base is not None and gb > 1.5 * base + 2.0
                if grow or time.time() - last_log >= log_every:
                    log(f"[mem] footprint {gb:.1f} GB (settled {base if base is None else round(base, 1)}, "
                        f"RAM {total_ram_gb():.0f} GB" + (f", cap {limit:.1f}" if limit else "") + ")" + ("  WARNING: growing, possible leak" if grow else ""))
                    last_log = time.time()
                if limit and gb > limit:
                    log(f"[mem] ABORT: footprint {gb:.1f} GB > safety cap {limit:.1f} GB "
                        f"(LAB_MEM_LIMIT_GB)")
                    os._exit(86)
            time.sleep(every)
    threading.Thread(target=run, daemon=True, name="memguard").start()
