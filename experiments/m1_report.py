"""Aggregate M1 outputs into results.json + plots. Pure analysis of saved hits; no models are run."""
from __future__ import annotations

import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from lab.data.counterfact import RELATION_NAMES  # noqa: E402
from lab.metrics import bootstrap_mean_ci, bootstrap_ratio_ci  # noqa: E402
from lab.runs import dump  # noqa: E402

CONTROLS = ["random_rotation", "shuffled_fit", "unmapped", "mean_key"]
PAPER = dict(transfer_median=0.41, selfswap_median=0.55, ratio_median=0.73, ratio_range=[0.60, 0.93],
             best_control_max=0.022, pca256_frac=0.74, chain_median=0.99, mknn_transfer=0.045)
FAMILY = {"qwen1.5b": "qwen", "qwen3b": "qwen", "smollm1.7b": "smollm", "olmo1b": "olmo"}


def _load(d):
    out = {}
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".json") and "__" in fn and not fn.startswith("selfswap"):
            with open(os.path.join(d, fn)) as f:
                out[fn[:-5]] = json.load(f)
    return out


def _diff_ci(a, b, groups, n_boot, seed=0):
    """CI of mean(a)-mean(b) (paired, clustered)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    sd = np.bincount(inv, weights=a - b, minlength=len(uniq))
    cnt = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boots = sd[idx].sum(1) / cnt[idx].sum(1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return dict(diff=float((a - b).mean()), lo=float(lo), hi=float(hi))


def report(ctx):
    cfg, facts = ctx.cfg, ctx.facts
    nb = cfg.get("n_boot", 10000)
    P = ctx.path
    res = dict(paper=PAPER, pairs={}, sweep={}, selfswap_curves={}, extras={})
    with open(P("selection.json")) as f:
        res["selection"] = json.load(f)
    res["recall"] = {m: float(np.mean(ctx.recall(m))) for m in cfg["models"]}
    res["recall_selected"] = {m: float(np.mean([ctx.recall(m)[x["id"]] for x in facts
                                                if x["relation"] in res["selection"]["relations"]]))
                              for m in cfg["models"]}
    for fn in sorted(os.listdir(P("sweep"))):
        with open(P("sweep", fn)) as f:
            d = json.load(f)
        if fn.startswith("selfswap"):
            res["selfswap_curves"][d["recipient"]] = d
        else:
            res["sweep"][fn[:-5]] = {k: d[k] for k in ["chosen", "chosen_frac_depth", "val_diag", "n_train", "n_val_swaps"]}
    sweeps = _load(P("sweep"))
    tests = _load(P("test"))
    for key, t in tests.items():
        groups = [facts[s]["subject"] for s, _ in t["swaps"]]
        rels = np.array([facts[s]["relation"] for s, _ in t["swaps"]])
        h = {k: np.array(v) for k, v in t["hits"].items()}
        r = dict(layers=t["layers"], n=len(groups), n_train=t["n_train"], self_best_layer=t["self_best_layer"])
        r["acc"] = {k: bootstrap_mean_ci(v, groups, n_boot=nb) for k, v in h.items()}
        r["ratio_transfer_selfswap"] = bootstrap_ratio_ci(h["transfer"], h["self_swap"], groups, n_boot=nb)
        best_ctrl = max(CONTROLS, key=lambda c: h[c].mean())
        r["best_control"] = best_ctrl
        r["transfer_minus_best_control"] = _diff_ci(h["transfer"], h[best_ctrl], groups, nb)
        r["selfswap_minus_best_control"] = _diff_ci(h["self_swap"], h[best_ctrl], groups, nb)
        r["kept_original_answer"] = {k: float(np.mean(v)) for k, v in t["kept_orig"].items()}
        per_rel = {}
        for rel in sorted(set(rels)):
            m = rels == rel
            g = [g_ for g_, mm in zip(groups, m) if mm]
            per_rel[rel] = dict(name=RELATION_NAMES[rel], n=int(m.sum()),
                                **{k: bootstrap_mean_ci(h[k][m], g, n_boot=2000) for k in
                                   ["self_swap", "transfer", "mean_key", "random_rotation"]})
        r["per_relation"] = per_rel
        res["pairs"][key] = r
    for key, e in _load(P("extras")).items():
        t = tests[key]
        tr = np.mean(t["hits"]["transfer"])
        x = dict(pca={k: dict(acc=float(np.mean(v)), frac_of_full=float(np.mean(v) / tr) if tr else None)
                      for k, v in e["pca"].items()})
        mk_grid = e["mknn"]["grid"]
        val_grid = sweeps[key]["grid"]
        ks = sorted(mk_grid)
        a = np.array([mk_grid[k] for k in ks])
        b = np.array([val_grid[k] for k in ks])
        from scipy.stats import spearmanr
        x["mknn"] = dict(chosen=e["mknn"]["chosen"], transfer=float(np.mean(e["mknn"]["hits"])),
                         frac_of_val_chosen=float(np.mean(e["mknn"]["hits"]) / tr) if tr else None,
                         spearman_mknn_vs_val_transfer=float(spearmanr(a, b).statistic))
        x["chains"] = {c: dict(mid_layer=v["mid_layer"], n=v["n"], chain=float(np.mean(v["chain"])),
                               direct=float(np.mean(v["direct"])),
                               ratio=bootstrap_ratio_ci(v["chain"], v["direct"], n_boot=2000))
                       for c, v in e["chains"].items()}
        res["extras"][key] = x
    # summaries
    if res["pairs"]:
        pr = res["pairs"]
        ratios = [p["ratio_transfer_selfswap"]["ratio"] for p in pr.values()]
        res["summary"] = dict(
            n_pairs=len(pr),
            transfer_median=float(np.median([p["acc"]["transfer"]["mean"] for p in pr.values()])),
            selfswap_median=float(np.median([p["acc"]["self_swap"]["mean"] for p in pr.values()])),
            ratio_median=float(np.median(ratios)), ratio_range=[float(min(ratios)), float(max(ratios))],
            best_control_max=float(max(p["acc"][p["best_control"]]["mean"] for p in pr.values())),
            pairs_transfer_above_best_control=int(sum(p["transfer_minus_best_control"]["lo"] > 0 for p in pr.values())),
            ratio_within_family=float(np.median([p["ratio_transfer_selfswap"]["ratio"] for k, p in pr.items()
                                                 if FAMILY[k.split("__")[0]] == FAMILY[k.split("__")[1]]] or [np.nan])),
            ratio_cross_family=float(np.median([p["ratio_transfer_selfswap"]["ratio"] for k, p in pr.items()
                                                if FAMILY[k.split("__")[0]] != FAMILY[k.split("__")[1]]])),
            chosen_recipient_frac_depth=[res["sweep"][k]["chosen_frac_depth"][1] for k in pr],
            chosen_donor_frac_depth=[res["sweep"][k]["chosen_frac_depth"][0] for k in pr],
        )
        if res["extras"]:
            ex = res["extras"].values()
            res["summary"]["pca_frac_median"] = {k: float(np.median([e["pca"][k]["frac_of_full"] for e in ex if k in e["pca"]]))
                                                 for k in next(iter(ex))["pca"]}
            ch = [c["ratio"]["ratio"] for e in ex for c in e["chains"].values()]
            res["summary"]["chain_ratio_median"] = float(np.median(ch)) if ch else None
            res["summary"]["chain_ratio_min"] = float(np.min(ch)) if ch else None
            res["summary"]["mknn_transfer_median"] = float(np.median([e["mknn"]["transfer"] for e in ex]))
            res["summary"]["mknn_frac_median"] = float(np.median([e["mknn"]["frac_of_val_chosen"] for e in ex]))
            res["summary"]["mknn_spearman_median"] = float(np.median([e["mknn"]["spearman_mknn_vs_val_transfer"] for e in ex]))
    dump(res, P("results.json"))
    _plots(ctx, res, sweeps)
    ctx.log("[report] wrote results.json and plots")
    return res


def _plots(ctx, res, sweeps):
    P = ctx.path
    # sweep heatmaps
    keys = sorted(sweeps)
    if keys:
        n = len(keys)
        cols = 4
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.4 * rows), squeeze=False)
        for ax, k in zip(axes.flat, keys):
            g = sweeps[k]["grid"]
            cells = [tuple(map(int, c.split(","))) for c in g]
            la = sorted({c[0] for c in cells})
            lb = sorted({c[1] for c in cells})
            M = np.full((len(la), len(lb)), np.nan)
            for (a, b), v in zip(cells, g.values()):
                M[la.index(a), lb.index(b)] = v
            im = ax.imshow(M, origin="lower", aspect="auto", cmap="viridis", vmin=0)
            ax.set_xticks(range(len(lb)), lb, fontsize=6)
            ax.set_yticks(range(len(la)), la, fontsize=6)
            ax.set_xlabel("recipient layer", fontsize=7)
            ax.set_ylabel("donor layer", fontsize=7)
            ax.set_title(k.replace("__", " → ") + f"  best {sweeps[k]['chosen']}", fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.04)
        for ax in list(axes.flat)[n:]:
            ax.axis("off")
        fig.suptitle("Validation transfer accuracy over (donor layer, recipient layer); unevaluated cells blank")
        fig.tight_layout()
        fig.savefig(P("plots", "sweep_heatmaps.png"), dpi=130)
        plt.close(fig)
    # self-swap curves
    if res["selfswap_curves"]:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for m, d in res["selfswap_curves"].items():
            L = len(d["curve"]) + 1
            xs = [int(k) / L for k in d["curve"]]
            ax.plot(xs, list(d["curve"].values()), marker=".", label=m)
        ax.set_xlabel("recipient layer / depth")
        ax.set_ylabel("val self-swap accuracy")
        ax.legend(fontsize=7)
        ax.axvspan(0.22, 0.38, color="grey", alpha=0.15, label="paper transfer peak")
        fig.tight_layout()
        fig.savefig(P("plots", "selfswap_curves.png"), dpi=130)
        plt.close(fig)
    # per-pair bars
    if res["pairs"]:
        ks = sorted(res["pairs"])
        conds = ["self_swap", "transfer"] + CONTROLS
        colors = ["#4c72b0", "#dd8452", "#999999", "#bbbbbb", "#cccccc", "#777777"]
        fig, ax = plt.subplots(figsize=(max(8, 1.1 * len(ks)), 4))
        w = 0.8 / len(conds)
        for i, c in enumerate(conds):
            m = [res["pairs"][k]["acc"][c]["mean"] for k in ks]
            lo = [res["pairs"][k]["acc"][c]["mean"] - res["pairs"][k]["acc"][c]["lo"] for k in ks]
            hi = [res["pairs"][k]["acc"][c]["hi"] - res["pairs"][k]["acc"][c]["mean"] for k in ks]
            ax.bar(np.arange(len(ks)) + i * w, m, w, yerr=[lo, hi], label=c, color=colors[i], capsize=1.5)
        ax.set_xticks(np.arange(len(ks)) + 0.4 - w / 2, [k.replace("__", "\n→ ") for k in ks], fontsize=6)
        ax.set_ylabel("test accuracy (95% CI)")
        ax.axhline(0.41, color="#dd8452", ls=":", lw=1)
        ax.axhline(0.55, color="#4c72b0", ls=":", lw=1)
        ax.legend(fontsize=7, ncol=3)
        ax.set_title("Held-out swaps per ordered pair (dotted: paper medians, transfer 41% / self-swap 55%)", fontsize=9)
        fig.tight_layout()
        fig.savefig(P("plots", "pairs_test.png"), dpi=130)
        plt.close(fig)
        # per relation (median over pairs)
        rels = sorted({r for p in res["pairs"].values() for r in p["per_relation"]})
        fig, ax = plt.subplots(figsize=(10, 3.5))
        for i, c in enumerate(["self_swap", "transfer", "mean_key"]):
            vals = [np.nanmedian([p["per_relation"][r][c]["mean"] for p in res["pairs"].values() if r in p["per_relation"]])
                    for r in rels]
            ax.bar(np.arange(len(rels)) + i * 0.27, vals, 0.27, label=c, color=colors[[0, 1, 5][i]])
        ax.set_xticks(np.arange(len(rels)) + 0.27, [RELATION_NAMES[r] for r in rels], rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("median over pairs")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(P("plots", "per_relation.png"), dpi=130)
        plt.close(fig)
    if res["extras"]:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for k, e in res["extras"].items():
            ks = sorted(e["pca"], key=lambda s: int(s[3:]))
            ax.plot([int(s[3:]) for s in ks], [e["pca"][s]["frac_of_full"] for s in ks], color="grey", alpha=0.4, lw=0.8)
        med = res["summary"]["pca_frac_median"]
        ks = sorted(med, key=lambda s: int(s[3:]))
        ax.plot([int(s[3:]) for s in ks], [med[s] for s in ks], color="k", marker="o", label="median (ours)")
        paper = {16: .04, 32: .13, 64: .35, 128: .57, 256: .74, 512: .87, 1024: .90}
        ax.plot(list(paper), list(paper.values()), color="#dd8452", marker="s", ls="--", label="Plato's Key")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("principal components kept")
        ax.set_ylabel("fraction of full-rotation transfer")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(P("plots", "pca_truncation.png"), dpi=130)
        plt.close(fig)
