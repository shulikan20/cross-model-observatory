"""Scorer for COM-2b (FINDINGS 2026-12-15 "Pre-registration: COM-2b"). Writes runs/p2-com2b/score.json and score.txt."""
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN = os.path.join(ROOT, "runs", "p2-com2b")


def main():
    out, lines = {}, []
    for fn in sorted(os.listdir(RUN)):
        if not fn.endswith(".json") or fn.startswith(("config", "score")):
            continue
        d = json.load(open(os.path.join(RUN, fn))); rows = d["rows"]; m = d["model"]
        truth = {"colour": "c", "material": "m"}; wr = {"colour": "wc", "material": "wm"}
        acc = lambda key, att, f=truth: float(np.mean([r[key] == r[f[att]] for r in rows]))  # noqa: E731
        t2 = {att: acc(f"text2|{att}", att) for att in truth}
        info = lambda key: float(np.mean([(acc(f"{key}|{att}", att) - 1 / 8) / (t2[att] - 1 / 8) for att in truth]))  # noqa: E731
        conds = sorted({k.rsplit("|", 1)[0].split("@", 1)[1] for k in rows[0] if "@" in k})
        res = {}
        for c in conds:
            e = {s: info(f"{s}@{c}") for s in ("self", "wrong", "cross", "noise")}
            e["wrong_follows_wrong"] = float(np.mean([acc(f"wrong@{c}|{att}", att, wr) for att in truth]))
            e["wrong_follows_true"] = float(np.mean([acc(f"wrong@{c}|{att}", att) for att in truth]))
            res[c] = e
        best = max(res, key=lambda c: res[c]["self"])
        out[m] = dict(sender=d["sender"], text2=t2, none=info("none"), conds=res, best=best)
    # pre-registered: positive if self >= 0.25 in some cross-depth condition in >= 2/3 receivers, with wrong following
    # its own attributes (>= true) and noise <= 0.1 there; and the SAME condition >= 0.25 in >= 2 receivers.
    ok = defaultdict(list)
    for m, e in out.items():
        for c, v in e["conds"].items():
            if v["self"] >= 0.25 and v["wrong_follows_wrong"] >= v["wrong_follows_true"] and v["noise"] <= 0.1:
                ok[c].append(m)
    n = len(out)
    pos_any = sum(any(m in ms for ms in ok.values()) for m in out) >= int(np.ceil(2 / 3 * n))
    same = {c: ms for c, ms in ok.items() if len(ms) >= 2}
    verdict = "positive" if (pos_any and same) else "negative"
    json.dump(dict(per_model=out, qualifying=ok, same_condition=same, verdict=verdict), open(os.path.join(RUN, "score.json"), "w"), indent=1)
    for m, e in out.items():
        lines.append(f"== {m} (cross sender {e['sender']}) text2 {e['text2']} none {e['none']:+.2f}")
        top = sorted(e["conds"].items(), key=lambda kv: -kv[1]["self"])[:6]
        for c, v in top:
            lines.append(f"  {c:28s} self {v['self']:+.2f} cross {v['cross']:+.2f} wrong {v['wrong']:+.2f} noise {v['noise']:+.2f}"
                         f"  wrong->wrongattr {v['wrong_follows_wrong']:.2f} / true {v['wrong_follows_true']:.2f}")
        mx = max(v["noise"] for v in e["conds"].values())
        lines.append(f"  max noise {mx:+.2f}; max cross {max(v['cross'] for v in e['conds'].values()):+.2f}")
    lines.append(f"== qualifying {dict(ok)}; same condition in >=2: {same}; VERDICT {verdict}")
    open(os.path.join(RUN, "score.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
