"""D-047 audit of H-035 (FINDINGS 2026-12-16): multi-seed random-init ViT floor for the vision -> LM relation stitch.

Reads runs/<run>/explore_<lm>.json written by p2_relations_stitch with --rand-seeds. For each source, the best alpha
(1 or 3) on cross-type accuracy, as in the original scorer. Chance is 0.5.
  trained = mean(dinov2s, vit-sup);  random = median over the random-init ViT seeds (vit-rand = seed 0, vit-rand<k>).
  ratio = (random - 0.5) / (trained - 0.5), pooled as the mean over LMs of each.
Reading (D-047): generic if ratio >= 0.5; donor-specific if <= 0.2; otherwise intermediate.
Secondary: the H-035 P1 margin rule with the multi-seed floor, trained >= max(random seeds) + 0.10, per LM.

    python3 experiments/p2_relations_randdonor_score.py runs/p2-relations-stitch-randdonor
"""
import glob
import json
import os
import sys

import numpy as np


def best(cells, src):
    return max(cells[f"{src}|{a}"]["cross"] for a in ("1.0", "3.0"))


def main(run):
    out, T, R = [], [], []
    rows = {}
    for f in sorted(glob.glob(os.path.join(run, "explore_*.json"))):
        r = json.load(open(f)); c = r["cells"]
        rand = sorted(s[:-5] for s in {k.rsplit("|", 1)[0] for k in c} if s.startswith("vit-rand"))
        tr = float(np.mean([best(c, "dinov2s|mean"), best(c, "vit-sup|mean")]))
        rv = [best(c, f"{s}|mean") for s in rand]
        rows[r["model"]] = dict(trained=tr, random=rv, random_median=float(np.median(rv)), random_max=max(rv),
                                p1_multiseed=bool(tr >= max(rv) + 0.10), layer=r["chosen_layer"],
                                oracle=r["oracle_test"]["cross"])
        T.append(tr); R.append(float(np.median(rv)))
        out.append(f"{r['model']:12s} trained {tr:.3f} | random median {np.median(rv):.3f} max {max(rv):.3f} "
                   f"seeds {' '.join(f'{x:.2f}' for x in rv)} | P1 multi-seed {'met' if rows[r['model']]['p1_multiseed'] else 'NOT met'}")
    t, rr = float(np.mean(T)), float(np.mean(R))
    ratio = (rr - 0.5) / (t - 0.5)
    reading = "generic" if ratio >= 0.5 else ("donor-specific" if ratio <= 0.2 else "intermediate")
    out.append(f"pooled: trained {t:.3f} random {rr:.3f} ratio above chance {ratio:.2f} -> {reading}")
    open(os.path.join(run, "score.txt"), "w").write("\n".join(out) + "\n")
    json.dump(dict(per_lm=rows, trained=t, random=rr, ratio=ratio, reading=reading),
              open(os.path.join(run, "score.json"), "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
