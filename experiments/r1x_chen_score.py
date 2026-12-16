"""Score R1-X-1 (FINDINGS 2026-12-16 pre-registration). Reads runs/r1x-chen/stage1.json (and stage2.json if present).

Stage 1: reproduction criterion: mean over tasks of acc_transfer(alpha=1) >= mean acc_Bgt - 0.05 and >= 0.70.
Stage 2: E_x = (acc_x - 0.5) / (acc_Bgt - 0.5) on task-mean accuracies; ratios E_floor / E_trained; bootstrap over
test items within tasks (paired across conditions; rand seeds resampled at the top level); classes per
docs/r1_protocol.md section 4 over the cut grid.

    python3 experiments/r1x_chen_score.py runs/r1x-chen
"""
import json, os, sys
import numpy as np

SPEC, GEN = [0.1, 0.2, 0.3], [0.4, 0.5, 0.6]
B = 10000


def load(run):
    s1 = json.load(open(os.path.join(run, "stage1.json")))
    p2 = os.path.join(run, "stage2.json")
    s2 = json.load(open(p2)) if os.path.exists(p2) else None
    return s1, s2


def task_means(probe, pool, key):
    ks = [k for k in probe if k.endswith(f"|pool{pool}")]
    return np.array([np.mean(probe[k][key]) for k in ks])


def boot_idx(probe, pool, rng):
    ks = [k for k in probe if k.endswith(f"|pool{pool}")]
    return ks, [rng.integers(0, len(probe[k]["y"]), size=(B, len(probe[k]["y"]))) for k in ks]


def boot_mean(probe, ks, idx, key):
    """-> (B,) bootstrap distribution of the task-mean accuracy."""
    return np.mean([np.asarray(probe[k][key])[ix].mean(1) for k, ix in zip(ks, idx)], 0)


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main(run):
    s1, s2 = load(run)
    rng = np.random.default_rng(0)
    out = {"stage1": {}, "stage2": {}}
    for pool in ("all", "0"):
        p = s1["probe"]
        ks, idx = boot_idx(p, pool, rng)
        r = {}
        for key in ["A", "Bgt", "transfer:trained|a1", "transfer:trained|a0", "direct:trained"]:
            bm = boot_mean(p, ks, idx, key)
            r[key] = {"mean": float(task_means(p, pool, key).mean()), "ci": ci(bm)}
        gap = boot_mean(p, ks, idx, "transfer:trained|a1") - boot_mean(p, ks, idx, "Bgt")
        r["transfer_minus_Bgt"] = {"mean": float(gap.mean()), "ci": ci(gap)}
        r["per_task"] = {k: {kk: float(np.mean(p[k][kk])) for kk in p[k] if kk != "y"} for k in ks}
        if pool == "all":
            r["reproduced"] = bool(r["transfer:trained|a1"]["mean"] >= r["Bgt"]["mean"] - 0.05
                                   and r["transfer:trained|a1"]["mean"] >= 0.70)
        out["stage1"][f"pool{pool}"] = r
    out["stage1"]["ce"] = s1["ce"]; out["stage1"]["stitch"] = s1["stitch"]; out["stage1"]["n_fit_tokens"] = s1["n_fit_tokens"]

    if s2 is not None:
        for pool in ("all", "0"):
            p1, p2 = s1["probe"], s2["probe"]
            ks, idx = boot_idx(p1, pool, rng)
            assert all(p1[k]["y"] == p2[k]["y"] for k in ks)
            merged = {k: {**p1[k], **{kk: v for kk, v in p2[k].items() if kk.startswith(("transfer", "direct"))}}
                      for k in ks}
            bg = boot_mean(merged, ks, idx, "Bgt")
            E = lambda acc: (acc - 0.5) / (bg - 0.5)
            Et = E(boot_mean(merged, ks, idx, "transfer:trained|a1"))
            Em = lambda key: (task_means(merged, pool, key).mean() - 0.5) / (task_means(merged, pool, "Bgt").mean() - 0.5)
            r = {"E_trained": {"mean": float(Em("transfer:trained|a1")), "ci": ci(Et)}}
            # random-init pooled: resample seeds at the top level
            seeds = ["rand1", "rand2", "rand3"]
            Er = np.stack([E(boot_mean(merged, ks, idx, f"transfer:{s}|a1")) for s in seeds])  # (3, B)
            pick = rng.integers(0, 3, size=(B, 3))
            Er_pool = Er[pick, np.arange(B)[:, None]].mean(1)
            floors = {"rand_pooled": (float(np.mean([Em(f"transfer:{s}|a1") for s in seeds])), Er_pool)}
            for f in ("emb", "shuf"):
                floors[f] = (float(Em(f"transfer:{f}|a1")), E(boot_mean(merged, ks, idx, f"transfer:{f}|a1")))
            for s in seeds:
                floors[s] = (float(Em(f"transfer:{s}|a1")), Er[seeds.index(s)])
            for f, (m, dist) in floors.items():
                r[f"E_{f}"] = {"mean": m, "ci": ci(dist)}
                r[f"diff_trained_minus_{f}"] = {"mean": float(r["E_trained"]["mean"] - m), "ci": ci(Et - dist)}
                r[f"ratio_{f}"] = float(m / r["E_trained"]["mean"])
            r["direct"] = {f: float(task_means(merged, pool, f"direct:{f}").mean()) for f in
                           ["trained", "emb", "rand1", "rand2", "rand3"]}
            # classification (protocol section 4); applicable baselines: rand_pooled, shuf
            classes = {}
            for sc in SPEC:
                for gc in GEN:
                    excl = r["E_trained"]["ci"][0] > 0 and all(r[f"diff_trained_minus_{f}"]["ci"][0] > 0
                                                               for f in ("rand_pooled", "shuf"))
                    maxratio = max(r["ratio_rand_pooled"], r["ratio_shuf"])
                    if excl and maxratio <= sc:
                        c = "trained-specific"
                    elif maxratio >= gc:
                        c = "apparent"
                    else:
                        c = "intermediate"
                    classes[f"spec{sc}_gen{gc}"] = c
            r["classes"] = classes
            r["robust_class"] = classes[next(iter(classes))] if len(set(classes.values())) == 1 else "mixed"
            r["predictions"] = {
                "P2_apparent_rand_ratio_ge_0.5": r["ratio_rand_pooled"] >= 0.5,
                "P2_killed_rand_ratio_le_0.2": r["ratio_rand_pooled"] <= 0.2,
                "P3_emb_ratio_ge_0.8": r["ratio_emb"] >= 0.8, "P3_killed_emb_lt_0.5": r["ratio_emb"] < 0.5,
                "P4_shuf_ratio_le_0.3": r["ratio_shuf"] <= 0.3, "P4_killed_shuf_gt_0.5": r["ratio_shuf"] > 0.5}
            out["stage2"][f"pool{pool}"] = r
    json.dump(out, open(os.path.join(run, "score.json"), "w"), indent=1)
    s = out["stage1"]["poolall"]
    print("CE", {k: {kk: round(v, 3) for kk, v in d.items()} for k, d in out["stage1"]["ce"].items()})
    for k in ["A", "Bgt", "transfer:trained|a1", "transfer:trained|a0", "transfer_minus_Bgt"]:
        print(f"  {k:24s} {s[k]['mean']:.3f} [{s[k]['ci'][0]:.3f}, {s[k]['ci'][1]:.3f}]")
    print("  reproduced:", s["reproduced"])
    for pool, r in out["stage2"].items():
        print(pool, {k: (round(v["mean"], 3) if isinstance(v, dict) and "mean" in v else v) for k, v in r.items()
                     if k.startswith(("E_", "ratio_"))})
        print("  ", r["robust_class"], r["predictions"])


if __name__ == "__main__":
    main(sys.argv[1])
