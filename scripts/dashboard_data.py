"""Write the progress dashboard's data files from repo state.

Inputs: docs/progress.yaml (work plan), docs/progress_log.yaml (dated notes), hypotheses.json (board).
Outputs: runs/dashboard/{work,hypotheses,log}.json (rows), uploaded to the dashboard artifact.

    python3 scripts/dashboard_data.py
"""
import json
import os

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "runs", "dashboard")


def main():
    os.makedirs(OUT, exist_ok=True)
    plan = yaml.safe_load(open(os.path.join(ROOT, "docs", "progress.yaml")))
    work = [dict(item) | {"updated": plan["updated"], "eta_finish": plan["eta_finish"]} for item in plan["items"]]
    hyp = json.load(open(os.path.join(ROOT, "hypotheses.json")))["hypotheses"]
    plain = yaml.safe_load(open(os.path.join(ROOT, "docs", "hypotheses_plain.yaml")))
    hyp = [dict(id=h["id"], plain=plain.get(h["id"], {}).get("plain", ""), evidence=plain.get(h["id"], {}).get("evidence", ""),
                statement=h["statement"], mode=h["mode"], status=h["status"], prediction=h.get("prediction", ""),
                kill=h.get("kill_criterion", ""), family=h.get("family", ""), updated=h["updated"]) for h in hyp]
    log = yaml.safe_load(open(os.path.join(ROOT, "docs", "progress_log.yaml")))
    bigplan = sorted(yaml.safe_load(open(os.path.join(ROOT, "docs", "plan.yaml"))), key=lambda r: r["order"])
    json.dump(bigplan, open(os.path.join(OUT, "plan.json"), "w"), indent=1)
    for name, rows in (("work", work), ("hypotheses", hyp), ("log", log)):
        json.dump(rows, open(os.path.join(OUT, f"{name}.json"), "w"), indent=1)
    print(f"work {len(work)} hypotheses {len(hyp)} log {len(log)}")


if __name__ == "__main__":
    main()
