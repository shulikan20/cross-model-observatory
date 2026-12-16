"""Export the experiment registry (lab.db) as a markdown appendix and a CSV.

Per hypothesis: id, line of evidence, status, evidence level, mode, statement, pre-registered prediction and kill
criterion, linked runs with models / design size read from each run's config, latest status note, and other
hypotheses whose statement or notes cite it (dependencies).

    python3 scripts/export_registry.py   ->  docs/registry_export.md, docs/registry_export.csv
"""
import csv, json, os, re, sqlite3, sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LINE_NAMES = {
    "A": "in-context rule codes and rule-state transplants",
    "B": "language and form",
    "C": "vision to LM",
    "D": "conflict and resistance",
    "E": "communication between models",
    "F": "shared vs private; phase-1 transfer; convergence",
    "G": "affect words",
    "P": "untrained-donor audits / method (D-047, D-048, D-049)",
    "T": "formation over training (Pythia checkpoints; E3/E3b)",
    "O": "model organisms (synthetic worlds)",
}
EXTRA_LINES = {"H-084": "P", "H-085": "P", "H-086": "T", "H-087": "T", "H-088": "T", "H-089": "T", "H-090": "P",
               "H-080": "O", "H-082": "O", "H-083": "O"}
EVIDENCE_NOTES = {
    "H-001": "independently replicated (our replication of an external paper)",
    "H-019": "agrees with published convergence-over-training results",
    "H-081": "held-out families (Falcon3-3B, Gemma-2-2B) + independently written stimuli; same code",
    "H-086": "replicated across 7 independent training runs (PolyPythia); same code, family, task",
}
LEVEL = {"replicated": "replicated", "replicated_seeds": "repeated across training seeds (one implementation)", "confirmed_heldout": "held-out confirmation", "supported": "investigative support",
         "alive": "open", "proposed": "open (not yet tested)", "refuted": "refuted", "dropped": "dropped"}


def ledger_lines():
    m, cur = {}, None
    for ln in open(os.path.join(ROOT, "docs/evidence_ledger.md")):
        h = re.match(r"## Line ([A-Z]):", ln)
        if h:
            cur = h.group(1)
        r = re.match(r"\| (H-\d{3}) \|", ln)
        if r and cur:
            m.setdefault(r.group(1), cur)
    m.update(EXTRA_LINES)
    return m


def run_design(cfg_json):
    try:
        c = json.loads(cfg_json or "{}")
    except Exception:
        return "", ""
    models = []
    for k in ("models", "recipients", "donors", "model", "pairs"):
        v = c.get(k)
        if isinstance(v, list):
            models += [m if isinstance(m, str) else "/".join(map(str, m)) for m in v]
        elif isinstance(v, str):
            models.append(v)
    seen = []
    [seen.append(m) for m in models if m not in seen]
    size = []
    if c.get("rules"):
        size.append(f"{len(c['rules'])} rules")
    for k in ("max_pairs_per_rule", "n_items", "n_pairs", "n_per_rule", "n_worlds", "n_random"):
        if k in c:
            size.append(f"{k}={c[k]}")
    if c.get("splits"):
        size.append("split " + "/".join(c["splits"]))
    return ", ".join(seen[:10]) + (" …" if len(seen) > 10 else ""), "; ".join(size)


def main():
    db = sqlite3.connect(os.path.join(ROOT, "lab.db"))
    lines = ledger_lines()
    H = db.execute("select id,statement,mode,prediction,kill_criterion,status,family from hypotheses order by id").fetchall()
    note = {}
    for hid, st, n, ts in db.execute("select hypothesis_id,status,note,ts from status_history order by ts"):
        note[hid] = (n or "").replace("\n", " ")
    runs = defaultdict(list)
    R = {}
    for rid, name, cfg, path in db.execute("select id, name, config, results_path from runs"):
        for k in (rid, name, path, "runs/" + rid):
            if k and k not in R:
                R[k] = (rid, cfg, path)
    for hid, ref in db.execute("select hypothesis_id, run_id from hypothesis_runs"):
        ref = ref.rstrip("/")
        if ref in R:
            runs[hid].append(R[ref])
        else:  # run folder not registered in lab.db: read its config.yaml if present
            cfgp = os.path.join(ROOT, ref if ref.startswith("runs/") else "runs/" + ref, "config.yaml")
            cfg = None
            if os.path.exists(cfgp):
                import yaml
                try:
                    cfg = json.dumps(yaml.safe_load(open(cfgp)))
                except Exception:
                    cfg = None
            runs[hid].append((ref, cfg, ref if ref.startswith("runs/") else "runs/" + ref))
    ids = [h[0] for h in H]
    texts = {h[0]: (h[1] or "") + " " + note.get(h[0], "") for h in H}
    deps = {i: [j for j in ids if j != i and re.search(rf"\b{i}\b", texts[j])] for i in ids}

    rows = []
    for hid, stmt, mode, pred, kill, status, fam in H:
        rr = runs.get(hid, [])
        mods, sizes = set(), set()
        for rid, cfg, path in rr:
            m, s = run_design(cfg)
            if m: mods.add(m)
            if s: sizes.add(s)
        rows.append(dict(id=hid, line=lines.get(hid, "?"), status=status,
                         evidence=EVIDENCE_NOTES.get(hid, LEVEL.get(status, status)), mode=mode or "",
                         statement=(stmt or "").replace("\n", " "), prediction=(pred or "").replace("\n", " "),
                         kill=(kill or "").replace("\n", " "),
                         runs="; ".join(sorted({p or r for r, _, p in rr})),
                         models=" | ".join(sorted(mods))[:400], design=" | ".join(sorted(sizes))[:300],
                         latest_note=note.get(hid, "")[:600], cited_by=", ".join(deps[hid])))
    with open(os.path.join(ROOT, "docs/registry_export.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    def cell(x, n=None):
        x = (x or "").replace("|", "/")
        return x if n is None or len(x) <= n else x[: n - 1] + "…"

    out = ["# Experiment registry export", "",
           f"*Generated by `scripts/export_registry.py` from `lab.db` ({len(rows)} hypotheses, "
           f"{db.execute('select count(*) from runs').fetchone()[0]} registered runs). Full untruncated text: "
           "`docs/registry_export.csv`.*", "",
           "**Lines of evidence** (results within one line share models, generator lineage and method, so they are not "
           "independent): " + "; ".join(f"**{k}** {v}" for k, v in LINE_NAMES.items()) + ".", "",
           "**Evidence levels:** replicated > held-out confirmation (pre-registered, one look at held-out items) > "
           "investigative support > open. *Held-out ≠ replicated.* Uncertainty: bootstrap 95% CIs exist for the RQ1 cluster "
           "(`docs/retrofit_ci.md`) and are quoted in FINDINGS where computed; most other results are medians over "
           "cells without CIs (stated as a limitation).", "",
           "## Summary by status", ""]
    by = defaultdict(list)
    for r in rows:
        by[r["status"]].append(r["id"])
    for s in ("replicated", "replicated_seeds", "confirmed_heldout", "supported", "alive", "proposed", "refuted", "dropped"):
        out.append(f"- **{s}** ({len(by[s])}): {', '.join(by[s])}")
    out += ["", "## Table (one row per hypothesis)", "",
            "| id | line | status / evidence | statement | prediction & kill (pre-registered) | models · design | runs | latest note | cited by |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        pk = cell(r["prediction"], 220) + (" **Kill:** " + cell(r["kill"], 160) if r["kill"] else "")
        out.append(f"| {r['id']} | {r['line']} | {r['status']}<br>*{cell(r['evidence'])}* | {cell(r['statement'], 260)} | "
                   f"{pk} | {cell(r['models'], 160)}<br>{cell(r['design'], 120)} | {cell(r['runs'], 140)} | "
                   f"{cell(r['latest_note'], 260)} | {cell(r['cited_by'], 80)} |")
    open(os.path.join(ROOT, "docs/registry_export.md"), "w").write("\n".join(out) + "\n")
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
