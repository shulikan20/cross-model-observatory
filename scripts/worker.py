"""Distributed job runner. The cloud container, the Mac (and later a GPU box) each run one worker on
their own clone of the same git branch. Git is the shared state:

  jobs/queue.yaml           the job list (id, cmd, done file, where it may run, dependencies)
  jobs/claims/<id>.json     who took a job and when (committed + pushed = the claim)
  jobs/status/<id>.json     finished / failed, with timings
  runs/<run>/...            results, committed after every job (and periodically while it runs)

A worker: pull -> pick the first job it may run whose dependencies are done and that nobody has
claimed -> commit+push a claim (a rejected push means another worker raced it: pull, re-check)
-> run -> commit+push the run folder and status -> repeat. Jobs are resumable (per-pair / per-step
outputs and cache/memo), so a killed job is simply re-run; a claim older than `stale_hours` whose
worker is not this one can be taken over (`--takeover`).

    python3 scripts/worker.py --name cloud            # loop until no runnable job is left
    python3 scripts/worker.py --name mac --once       # one job
    python3 scripts/worker.py --list                  # board of all jobs
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import socket
import subprocess
import sys
import threading
import time

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
Q = os.path.join(ROOT, "jobs", "queue.yaml")
CLAIMS = os.path.join(ROOT, "jobs", "claims")
STATUS = os.path.join(ROOT, "jobs", "status")
TRAILER = ("\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
           "Claude-Session: https://claude.ai/code/session_01MfGdgCbcE28cD21eoDV4wU")


def sh(*cmd, check=True):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"{' '.join(cmd)}: {r.stderr.strip()[:500]}")
    return r


def branch():
    return sh("git", "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()


def pull():
    for k in range(4):
        r = sh("git", "pull", "--no-rebase", "--no-edit", "-q", "origin", branch(), check=False)
        if r.returncode == 0:
            return True
        time.sleep(2 ** k * 5)
    return False


def commit_push(paths, msg):
    """Commit the given paths and push; on rejection merge the remote and retry. Returns True if pushed."""
    sh("git", "add", "-A", "--", *paths, check=False)
    if sh("git", "diff", "--cached", "--quiet", check=False).returncode == 0:
        return True
    sh("git", "commit", "-q", "-m", msg + TRAILER)
    for k in range(5):
        if sh("git", "push", "-q", "origin", branch(), check=False).returncode == 0:
            return True
        pull()
        time.sleep(2 ** k * 3)
    return False


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def load_queue():
    return yaml.safe_load(open(Q))["jobs"]


def state(job):
    if os.path.exists(os.path.join(STATUS, f"{job['id']}.json")):
        return json.load(open(os.path.join(STATUS, f"{job['id']}.json")))["state"]
    if job.get("done") and os.path.exists(os.path.join(ROOT, job["done"])):
        return "done"
    if os.path.exists(os.path.join(CLAIMS, f"{job['id']}.json")):
        return "claimed"
    return "open"


def claim_info(job):
    p = os.path.join(CLAIMS, f"{job['id']}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def runnable(job, me, jobs, takeover_h=None):
    where = job.get("where", "any")
    if where != "any" and me not in str(where).split(","):
        return False
    byid = {j["id"]: j for j in jobs}
    if any(state(byid[d]) != "done" for d in job.get("deps", [])):
        return False
    st = state(job)
    if st == "open":
        return True
    if st == "claimed":
        c = claim_info(job)
        if c["worker"] == me:  # my own claim from before a restart: resume
            return True
        if takeover_h is not None:
            age = (datetime.datetime.now(datetime.timezone.utc)
                   - datetime.datetime.fromisoformat(c["heartbeat"])).total_seconds() / 3600
            return age > takeover_h
    return False


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def run_job(job, me, sync_min):
    cp = os.path.join(CLAIMS, f"{job['id']}.json")
    info = dict(worker=me, host=socket.gethostname(), started=now(), heartbeat=now(), cmd=job["cmd"])
    write_json(cp, info)
    if not commit_push([cp], f"claim {job['id']} ({me})"):
        return "lost"
    out = os.path.join(ROOT, "runs", f"worker_{me}_{job['id']}.out")
    t0 = time.time()
    stop = threading.Event()
    paths = ["jobs", "runs", "lab.db"] + job.get("commit", [])

    def heartbeat():  # periodic commit of partial results + claim heartbeat, so nothing is lost
        while not stop.wait(sync_min * 60):
            info["heartbeat"] = now()
            write_json(cp, info)
            commit_push(paths, f"{job['id']}: partial results ({me})")
    th = threading.Thread(target=heartbeat, daemon=True)
    th.start()
    # 2026-12-16: job commands say "python3"; resolve it to this worker's interpreter (e.g. the project .venv),
    # so a worker started as .venv/bin/python works without an activated venv
    env = dict(os.environ, LAB_WORKER=me,
               PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    with open(out, "a") as f:
        f.write(f"\n=== {now()} {me} start: {job['cmd']}\n")
        f.flush()
        rc = subprocess.call(job["cmd"], shell=True, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
    stop.set()
    th.join()
    st = "done" if rc == 0 else "failed"
    write_json(os.path.join(STATUS, f"{job['id']}.json"),
               dict(state=st, worker=me, exit=rc, finished=now(), minutes=round((time.time() - t0) / 60, 1)))
    if st == "done":
        os.remove(cp)
    commit_push(paths, f"{job['id']}: {st} on {me}")
    return st


def board(jobs):
    for j in jobs:
        st = state(j)
        c = claim_info(j)
        extra = f" by {c['worker']} since {c['started']}, heartbeat {c['heartbeat']}" if st == "claimed" and c else ""
        print(f"{j['id']:28s} {st:8s} where={j.get('where', 'any'):10s} deps={j.get('deps', [])}{extra}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", help="worker name: cloud | mac | gpu")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--sync-min", type=float, default=20, help="partial-result commit interval")
    ap.add_argument("--takeover", type=float, default=None, help="take over claims with heartbeat older than H hours")
    ap.add_argument("--idle-exit", action="store_true", help="exit when nothing is runnable (default: wait)")
    a = ap.parse_args()
    pull()
    if a.list:
        board(load_queue())
        return
    assert a.name, "--name required"
    while True:
        pull()
        jobs = load_queue()
        job = next((j for j in jobs if runnable(j, a.name, jobs, a.takeover)), None)
        if job is None:
            left = [j for j in jobs if state(j) not in ("done",)]
            if a.idle_exit or not left:
                print(f"{now()} {a.name}: nothing runnable ({len(left)} not done)")
                return
            time.sleep(300)  # wait for deps finished elsewhere, or new jobs added to the queue
            continue
        print(f"{now()} {a.name}: running {job['id']}", flush=True)
        st = run_job(job, a.name, a.sync_min)
        print(f"{now()} {a.name}: {job['id']} -> {st}", flush=True)
        if a.once:
            return
        # a failed job keeps its 'failed' status (not retried); the worker carries on with the rest of the queue


if __name__ == "__main__":
    sys.exit(main())
