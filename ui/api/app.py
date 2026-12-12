"""Lab UI backend (FastAPI). Read-only on the engine's outputs: lab.db / hypotheses.json, runs/, jobs/,
FINDINGS.md, and precomputed view files (runs/views/*.json). It never computes results; the one write
is a job *request* (jobs/requests/), which the cloud session reviews before it enters the queue.

    uvicorn ui.api.app:app --port 8000        (from the repo root)
"""
from __future__ import annotations

import datetime
import glob
import json
import os
import re

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from lab import registry

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
app = FastAPI(title="Cross-Model Representation Lab")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000"], allow_methods=["*"], allow_headers=["*"])


def _json(path):
    with open(path) as f:
        return json.load(f)


@app.get("/api/overview")
def overview():
    con = registry.index_runs()
    runs = [dict(r) for r in con.execute("SELECT id, status, mode, updated FROM runs ORDER BY id DESC")]
    board = registry.board(con)
    counts = {}
    for h in board:
        counts[h["status"]] = counts.get(h["status"], 0) + 1
    return dict(n_runs=len(runs), runs=runs[:10], hypotheses=counts, jobs=jobs()["jobs"],
                report_mtime=datetime.datetime.fromtimestamp(os.path.getmtime(os.path.join(ROOT, "REPORT.md"))).isoformat())


@app.get("/api/runs")
def runs():
    con = registry.index_runs()
    return [dict(r) | {"config": None, "summary": None}
            for r in con.execute("SELECT * FROM runs ORDER BY id DESC")]


@app.get("/api/runs/{rid}")
def run(rid: str):
    con = registry.index_runs()
    r = con.execute("SELECT * FROM runs WHERE id=?", (rid,)).fetchone()
    if r is None:
        raise HTTPException(404)
    d = dict(r)
    p = os.path.join(ROOT, "runs", rid)
    d["files"] = sorted(os.path.relpath(f, p) for f in glob.glob(os.path.join(p, "**", "*"), recursive=True)
                        if os.path.isfile(f))
    log = os.path.join(p, "log.txt")
    d["log_tail"] = open(log).read()[-6000:] if os.path.exists(log) else ""
    d["hypotheses"] = [x[0] for x in con.execute("SELECT hypothesis_id FROM hypothesis_runs WHERE run_id=?", (rid,))]
    return d


@app.get("/api/runs/{rid}/file")
def run_file(rid: str, path: str):
    p = os.path.realpath(os.path.join(ROOT, "runs", rid, path))
    if not p.startswith(os.path.join(ROOT, "runs", rid)) or not os.path.isfile(p) or not p.endswith(".json"):
        raise HTTPException(404)
    return _json(p)


@app.get("/api/hypotheses")
def hypotheses():
    con = registry.connect()
    b = registry.board(con)
    for h in b:
        h["history"] = [dict(zip(("status", "note", "ts"), r[1:])) for r in con.execute(
            "SELECT * FROM status_history WHERE hypothesis_id=? ORDER BY ts", (h["id"],))]
    return b


@app.get("/api/jobs")
def jobs():
    q = yaml.safe_load(open(os.path.join(ROOT, "jobs", "queue.yaml")))["jobs"]
    out = []
    for j in q:
        st = os.path.join(ROOT, "jobs", "status", f"{j['id']}.json")
        cl = os.path.join(ROOT, "jobs", "claims", f"{j['id']}.json")
        state = _json(st) if os.path.exists(st) else None
        claim = _json(cl) if os.path.exists(cl) else None
        done = j.get("done") and os.path.exists(os.path.join(ROOT, j["done"]))
        out.append(j | {"status": state, "claim": claim,
                        "state": (state or {}).get("state") or ("done" if done else "claimed" if claim else "open")})
    return {"jobs": out}


class JobRequest(BaseModel):
    cmd: str
    note: str = ""
    where: str = "any"


@app.post("/api/job-requests")
def job_request(req: JobRequest):
    """A request only: the cloud session reviews jobs/requests/ before anything enters the queue."""
    d = os.path.join(ROOT, "jobs", "requests")
    os.makedirs(d, exist_ok=True)
    name = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + ".json"
    json.dump(req.model_dump() | {"requested": datetime.datetime.now().isoformat()}, open(os.path.join(d, name), "w"), indent=1)
    return {"saved": name}


@app.get("/api/findings")
def findings():
    text = open(os.path.join(ROOT, "FINDINGS.md")).read()
    parts = re.split(r"\n(?=## )", text)
    out = []
    for p in parts:
        m = re.match(r"## (.+)", p)
        if m:
            title = m.group(1)
            label = next((t for t in ("RESULT", "Pre-registration", "debug", "Observation") if t in title), "")
            out.append(dict(title=title, label=label, body=p))
    return out


@app.get("/api/report")
def report():
    return {"markdown": open(os.path.join(ROOT, "REPORT.md")).read()}


@app.get("/api/views")
def views():
    """Precomputed view files written by engine jobs (runs/views/<name>.json)."""
    return sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(ROOT, "runs", "views", "*.json")))


@app.get("/api/views/{name}")
def view(name: str):
    p = os.path.join(ROOT, "runs", "views", f"{name}.json")
    if not os.path.exists(p):
        raise HTTPException(404)
    return _json(p)
