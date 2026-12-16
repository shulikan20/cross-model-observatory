"""Experiment registry and hypothesis board (SQLite, lab.db at the repo root).

Runs: one row per run directory (config, git commit, argv, model revisions, mode, status, results path,
reproduce command). Hypotheses: statement, mode, prediction, kill criterion, status, linked runs, status
history. The UI only reads this database (and the run folders); it never computes results.

    python -m lab.registry index        # (re)index every runs/<date>_<name>/ folder
    python -m lab.registry show         # print the hypothesis board
"""
from __future__ import annotations

import datetime
import json
import os
import sqlite3
import sys

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DB = os.environ.get("LAB_DB", os.path.join(ROOT, "lab.db"))  # local, not committed (rebuilt from text)
BOARD_JSON = os.path.join(ROOT, "hypotheses.json")  # committed source of truth for the board
MODES = ("exploratory", "investigative", "confirmatory")
STATUSES = ("proposed", "running", "alive", "supported", "confirmed_heldout", "replicated_seeds", "replicated", "refuted", "dropped")

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY,              -- run folder name, e.g. 2026-12-11_m1-platos-key-v4
  name TEXT, date TEXT, mode TEXT, status TEXT,
  config TEXT,                      -- JSON
  git_commit TEXT, argv TEXT, models TEXT,  -- models: JSON {key: {hf_id, revision}}
  results_path TEXT, reproduce TEXT, summary TEXT, created TEXT, updated TEXT
);
CREATE TABLE IF NOT EXISTS hypotheses (
  id TEXT PRIMARY KEY,              -- e.g. H-001
  statement TEXT NOT NULL, mode TEXT NOT NULL, prediction TEXT, kill_criterion TEXT,
  status TEXT NOT NULL, family TEXT, findings_ref TEXT, created TEXT, updated TEXT
);
CREATE TABLE IF NOT EXISTS hypothesis_runs (
  hypothesis_id TEXT, run_id TEXT, role TEXT, PRIMARY KEY (hypothesis_id, run_id)
);
CREATE TABLE IF NOT EXISTS status_history (
  hypothesis_id TEXT, status TEXT, note TEXT, ts TEXT
);
"""


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def connect(path: str | None = None) -> sqlite3.Connection:
    con = sqlite3.connect(path or DB, timeout=30)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    if path is None and os.path.exists(BOARD_JSON) and con.execute("SELECT count(*) FROM hypotheses").fetchone()[0] == 0:
        _import_board(con)
    return con


def _import_board(con):
    d = json.load(open(BOARD_JSON))
    for h in d["hypotheses"]:
        con.execute("INSERT OR REPLACE INTO hypotheses VALUES (?,?,?,?,?,?,?,?,?,?)",
                    tuple(h[k] for k in ("id", "statement", "mode", "prediction", "kill_criterion", "status", "family",
                                         "findings_ref", "created", "updated")))
    for r in d["hypothesis_runs"]:
        con.execute("INSERT OR IGNORE INTO hypothesis_runs VALUES (?,?,?)", tuple(r))
    for r in d["status_history"]:
        con.execute("INSERT INTO status_history VALUES (?,?,?,?)", tuple(r))
    con.commit()


def export_board(con):
    """Write the board to hypotheses.json (text, diff-able, merge-safe), so every machine shares it."""
    if con.execute("PRAGMA database_list").fetchone()[2] != os.path.abspath(DB):
        return
    d = dict(hypotheses=[dict(r) for r in con.execute("SELECT * FROM hypotheses ORDER BY id")],
             hypothesis_runs=[list(r) for r in con.execute("SELECT * FROM hypothesis_runs ORDER BY 1, 2")],
             status_history=[list(r) for r in con.execute("SELECT * FROM status_history ORDER BY ts, 1")])
    tmp = BOARD_JSON + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, BOARD_JSON)


def _models_from_cfg(cfg):
    out = {}
    for k, v in (cfg.get("models") or {}).items() if isinstance(cfg.get("models"), dict) else []:
        if isinstance(v, dict):
            out[k] = {"hf_id": v.get("hf_id") or v.get("id"), "revision": v.get("revision")}
    return out


def register_run(run_dir: str, cfg: dict, mode: str | None = None, status: str = "running", con=None):
    """Called by lab.runs.make_run_dir. Idempotent: re-registering a folder updates it."""
    rid = os.path.basename(os.path.normpath(run_dir))
    argv = " ".join(sys.argv)
    debug = any(t in rid for t in ("debug", "smoke"))
    mode = "exploratory" if debug else (mode or cfg.get("mode") or "confirmatory")
    reproduce = f"python3 -m {sys.argv[0].replace(os.sep, '.').removesuffix('.py').split('cross-model-observatory.')[-1]}" \
        if sys.argv and sys.argv[0] else ""
    reproduce = ("python3 " + argv) if argv and not argv.startswith("-m") else reproduce
    own = con is None
    con = con or connect()
    from .runs import git_commit
    con.execute("""INSERT INTO runs (id, name, date, mode, status, config, git_commit, argv, models, results_path,
                   reproduce, created, updated) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(id) DO UPDATE SET status=excluded.status, config=excluded.config,
                   git_commit=excluded.git_commit, argv=excluded.argv, updated=excluded.updated""",
                (rid, cfg.get("name"), str(cfg.get("date")), mode, status, json.dumps(cfg, default=str), git_commit(), argv,
                 json.dumps(_models_from_cfg(cfg)), os.path.relpath(run_dir, ROOT), reproduce, now(), now()))
    con.commit()
    if own:
        con.close()
    return rid


def set_run_status(run_id: str, status: str, summary: dict | None = None):
    con = connect()
    con.execute("UPDATE runs SET status=?, summary=COALESCE(?, summary), updated=? WHERE id=?",
                (status, json.dumps(summary) if summary is not None else None, now(), run_id))
    con.commit()
    con.close()


def index_runs(con=None):
    """Backfill / refresh from runs/: status = done if results.json or summary.json exists, else partial."""
    con = con or connect()
    rd = os.path.join(ROOT, "runs")
    for d in sorted(os.listdir(rd)):
        p = os.path.join(rd, d)
        if not os.path.isdir(p) or not os.path.exists(os.path.join(p, "config.yaml")):
            continue
        cfg = yaml.safe_load(open(os.path.join(p, "config.yaml"))) or {}
        gc = open(os.path.join(p, "git_commit.txt")).read().strip().splitlines() if os.path.exists(
            os.path.join(p, "git_commit.txt")) else []
        last = gc[-1] if gc else ""
        commit = last.split(" ")[1] if len(last.split(" ")) > 1 else ""
        argv = last.split("argv=", 1)[1] if "argv=" in last else ""
        done = any(os.path.exists(os.path.join(p, f)) for f in ("results.json", "summary.json"))
        mode = "exploratory" if any(t in d for t in ("debug", "smoke")) else (cfg.get("mode") or "confirmatory")
        summ = None
        for f in ("summary.json", "results.json"):
            fp = os.path.join(p, f)
            if os.path.exists(fp):
                try:
                    r = json.load(open(fp))
                    summ = r.get("summary", r) if isinstance(r, dict) else None
                    summ = json.dumps(summ)[:20000]
                except Exception:
                    pass
                break
        con.execute("""INSERT INTO runs (id, name, date, mode, status, config, git_commit, argv, models, results_path,
                       reproduce, summary, created, updated) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(id) DO UPDATE SET status=excluded.status, mode=excluded.mode, summary=excluded.summary,
                       git_commit=excluded.git_commit, argv=excluded.argv, updated=excluded.updated""",
                    (d, cfg.get("name"), str(cfg.get("date")), mode, "done" if done else "partial",
                     json.dumps(cfg, default=str), commit, argv, json.dumps(_models_from_cfg(cfg)),
                     os.path.relpath(p, ROOT), ("python3 " + argv) if argv else "", summ, now(), now()))
    con.commit()
    return con


def add_hypothesis(hid, statement, mode, prediction="", kill_criterion="", status="proposed", family="",
                   findings_ref="", runs=(), note="created", con=None):
    assert mode in MODES and status in STATUSES, (mode, status)
    own = con is None
    con = con or connect()
    exists = con.execute("SELECT status FROM hypotheses WHERE id=?", (hid,)).fetchone()
    if exists is None:
        con.execute("INSERT INTO hypotheses VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (hid, statement, mode, prediction, kill_criterion, status, family, findings_ref, now(), now()))
        con.execute("INSERT INTO status_history VALUES (?,?,?,?)", (hid, status, note, now()))
    for r in runs:
        con.execute("INSERT OR IGNORE INTO hypothesis_runs VALUES (?,?,?)", (hid, r, "evidence"))
    con.commit()
    export_board(con)
    if own:
        con.close()


def set_status(hid, status, note, runs=(), con=None):
    """Statement, prediction and kill criterion are never edited; only status moves, with a note."""
    assert status in STATUSES
    own = con is None
    con = con or connect()
    con.execute("UPDATE hypotheses SET status=?, updated=? WHERE id=?", (status, now(), hid))
    con.execute("INSERT INTO status_history VALUES (?,?,?,?)", (hid, status, note, now()))
    for r in runs:
        con.execute("INSERT OR IGNORE INTO hypothesis_runs VALUES (?,?,?)", (hid, r, "evidence"))
    con.commit()
    export_board(con)
    if own:
        con.close()


def board(con=None):
    con = con or connect()
    rows = con.execute("SELECT * FROM hypotheses ORDER BY id").fetchall()
    return [dict(r) | {"runs": [x[0] for x in con.execute(
        "SELECT run_id FROM hypothesis_runs WHERE hypothesis_id=?", (r["id"],))]} for r in rows]


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "show"
    if cmd == "index":
        c = index_runs()
        print(c.execute("SELECT count(*) FROM runs").fetchone()[0], "runs indexed")
    else:
        for h in board():
            print(f"{h['id']} [{h['mode']}/{h['status']}] {h['statement']}  runs={h['runs']}")
