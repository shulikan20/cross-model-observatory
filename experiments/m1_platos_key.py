"""Milestone 1: small-scale replication of Plato's Key.

    python -m experiments.m1_platos_key --config configs/m1.yaml [--stages data,extract,select,sweep,test,extras,report]

Stages are resumable: each writes its outputs into the run directory and is skipped
if they exist. The `test` and `extras` stages read held-out test facts; they are meant
to be run once, after the design is frozen on validation.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time

import numpy as np
import yaml

from lab import align, models
from lab.data import counterfact as cf
from lab.extract import extract, load_cache
from lab.metrics import bootstrap_mean_ci, bootstrap_ratio_ci, mknn
from lab.runs import Logger, dump, make_run_dir
from lab.swaps import build_swaps, run_patched

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONTROLS = ["random_rotation", "shuffled_fit", "unmapped", "mean_key"]


# ----------------------------------------------------------------------------- helpers
class Ctx:
    def __init__(self, cfg, run_dir, log):
        self.cfg, self.run_dir, self.log = cfg, run_dir, log
        self.facts = None
        self._states = {}
        self._meta = {}

    def path(self, *p):
        return os.path.join(self.run_dir, *p)

    def cache_dir(self, model):
        return cache_dir(self.cfg, model)

    def meta(self, model):
        if model not in self._meta:
            with open(os.path.join(self.cache_dir(model), "meta.json")) as f:
                self._meta[model] = json.load(f)
        return self._meta[model]

    def states(self, model):
        """subj states (L+1, n, d) float16, kept for at most three models at a time."""
        if model not in self._states:
            if len(self._states) >= 3:
                self._states.pop(next(iter(self._states)))
            self._states[model], _ = load_cache(self.cache_dir(model), "subj")
        return self._states[model]

    def recall(self, model):
        return np.array(self.meta(model)["recall"], bool)

    def selected(self):
        with open(self.path("selection.json")) as f:
            return json.load(f)

    def joint_ids(self, model_list):
        s = self.selected()
        sel, bad = set(s["relations"]), set(s["outlier_ids"])
        ok = np.ones(len(self.facts), bool)
        for m in model_list:
            ok &= self.recall(m)
        return {f["id"] for f in self.facts if ok[f["id"]] and f["relation"] in sel and f["id"] not in bad}


def cache_dir(cfg, model):
    return os.path.join(ROOT, "cache", cfg["dataset"]["facts_sha256"][:12] + "_" + cfg["extract"]["prompt_format"], model)


def excluded_ids(run_dir):
    with open(os.path.join(run_dir, "selection.json")) as f:
        return set(json.load(f)["outlier_ids"])


def layer_grid(L, step, max_frac):
    hi = max(1, int(np.floor(max_frac * L)))
    return list(range(1, hi + 1, step))


def fit_map(kind, XA, XB, seed):
    rng = np.random.default_rng(seed)
    if kind == "transfer":
        return align.fit_procrustes(XA, XB, scale="spread")
    if kind == "transfer_ls_scale":
        return align.fit_procrustes(XA, XB, scale="ls")
    if kind == "random_rotation":
        return align.fit_random_rotation(XA, XB, rng)
    if kind == "shuffled_fit":
        return align.fit_shuffled(XA, XB, rng)
    if kind == "unmapped":
        return align.fit_identity(XA, XB)
    raise ValueError(kind)


def swap_vectors(ctx, kind, A, B, lA, lB, train_ids, swaps, seed=0):
    """Vectors (n_swaps, d_B) to place at the recipient's subject position for condition `kind`."""
    src = np.array([t for _, t in swaps])
    if kind == "no_patch":
        return [None] * len(swaps)
    SB = ctx.states(B)
    if kind == "self_swap":
        return SB[lB][src].astype(np.float64)
    tr = np.array(sorted(train_ids))
    if kind == "mean_key":
        mu = SB[lB][tr].astype(np.float64).mean(0)
        return np.repeat(mu[None], len(swaps), 0)
    SA = ctx.states(A)
    m = fit_map(kind, SA[lA][tr], SB[lB][tr], seed)
    return m(SA[lA][src].astype(np.float64))


def evaluate(ctx, model, tok, swaps, layer, vectors_by_cond, batch_size):
    """Run several conditions at one recipient layer in shared batches. Returns {cond: (hit, kept_orig, conts)}."""
    by_id = {f["id"]: f for f in ctx.facts}
    prompts, pos, vecs, ans, orig, tags = [], [], [], [], [], []
    meta = ctx._cur_meta
    for cond, V in vectors_by_cond.items():
        for k, (s, t) in enumerate(swaps):
            prompts.append(by_id[s]["prompt"])
            pos.append(meta["subj_pos"][s])
            vecs.append(V[k])
            ans.append(by_id[t]["answer"])
            orig.append(by_id[s]["answer"])
            tags.append(cond)
    hit, hit_orig, conts = run_patched(model, tok, prompts, pos, vecs, layer, ans, batch_size, extra_answers=orig)
    out = {}
    tags = np.array(tags)
    for cond in vectors_by_cond:
        sel = np.where(tags == cond)[0]
        out[cond] = (hit[sel], hit_orig[sel], [conts[i] for i in sel])
    return out


# ----------------------------------------------------------------------------- stages
def stage_data(ctx):
    dcfg = ctx.cfg["dataset"]
    raw = cf.ensure_raw()
    raw_sha = cf.sha256_file(raw)
    assert raw_sha == dcfg["raw_sha256"], f"CounterFact file changed: {raw_sha}"
    facts, stats = cf.build_facts(raw, dcfg["max_top_share"], dcfg["min_distinct"])
    cf.subject_split(facts, ctx.cfg["seed"], tuple(dcfg["split"]))
    path = os.path.join(ROOT, dcfg["facts_path"])
    cf.write_jsonl(facts, path)
    sha = cf.sha256_file(path)
    if dcfg.get("facts_sha256") and dcfg["facts_sha256"] != sha:
        raise RuntimeError(f"facts file hash {sha} != config {dcfg['facts_sha256']}")
    dcfg["facts_sha256"] = sha
    dump(dict(raw_sha256=raw_sha, facts_sha256=sha, n_facts=len(facts), **stats), ctx.path("data_stats.json"))
    ctx.log(f"[data] {len(facts)} facts, sha {sha[:12]}")


def stage_extract(ctx):
    for m in ctx.cfg["models"]:
        extract(m, ctx.facts, ctx.cache_dir(m), batch_size=ctx.cfg["extract"]["batch_size"], log=ctx.log)
    rec = {m: float(ctx.recall(m).mean()) for m in ctx.cfg["models"]}
    ctx.log(f"[extract] recall rates {rec}")


def stage_select(ctx):
    if os.path.exists(ctx.path("selection.json")):
        return
    ms = ctx.cfg["models"]
    # outlier keys (attention-sink-like massive activations, D-012): norm > k x layer median at any layer 1..L-1
    k_out = ctx.cfg["dataset"]["outlier_norm_ratio"]
    bad = set()
    outlier_counts = {}
    for m in ms:
        S, _ = load_cache(ctx.cache_dir(m), "subj")
        L = S.shape[0] - 1
        cnt = 0
        for l in range(1, L):
            n = np.linalg.norm(S[l].astype(np.float32), axis=1)
            ids = set(np.where(n > k_out * np.median(n))[0].tolist())
            cnt = max(cnt, len(ids))
            bad |= ids
        outlier_counts[m] = cnt
        del S
    pos0 = set()
    for m in ms:  # subject at sequence position 0 = attention sink in models without BOS (D-012b)
        pos0 |= {i for i, p in enumerate(ctx.meta(m)["subj_pos"]) if p == 0}
    bad |= pos0
    ok = np.ones(len(ctx.facts), bool)
    for m in ms:
        ok &= ctx.recall(m)
    ok[list(bad)] = False
    per_rel = {}
    for f in ctx.facts:
        r = per_rel.setdefault(f["relation"], dict(n=0, all_recall=0, **{m: 0 for m in ms}))
        r["n"] += 1
        r["all_recall"] += int(ok[f["id"]])
        for m in ms:
            r[m] += int(ctx.recall(m)[f["id"]])
    ranked = sorted(per_rel, key=lambda r: -per_rel[r]["all_recall"])
    mn = ctx.cfg["dataset"].get("min_all_recall", 0)
    chosen = sorted([r for r in ranked if per_rel[r]["all_recall"] >= mn][: ctx.cfg["dataset"]["n_relations"]])
    clean = {m: float(np.mean(ctx.meta(m)["subj_clean"])) for m in ms}
    dump(dict(relations=chosen, per_relation=per_rel, ranked=ranked, subj_token_clean_frac=clean,
              outlier_ids=sorted(bad), outlier_max_per_layer=outlier_counts, n_subject_at_pos0=len(pos0)),
         ctx.path("selection.json"))
    ctx.log(f"[select] {chosen}; excluded {len(bad)} outlier-key facts {outlier_counts}")


def stage_sweep(ctx):
    scfg = ctx.cfg["sweep"]
    ms = ctx.cfg["models"]
    seed = ctx.cfg["seed"]
    bs = ctx.cfg["patch_batch_size"]
    for B in ms:
        todo = [A for A in ms if A != B and not os.path.exists(ctx.path("sweep", f"{A}__{B}.json"))]
        self_path = ctx.path("sweep", f"selfswap__{B}.json")
        if not todo and os.path.exists(self_path):
            continue
        os.makedirs(ctx.path("sweep"), exist_ok=True)
        model, tok = models.load(B)
        ctx._cur_meta = ctx.meta(B)
        LB = models.n_layers(model)
        if not os.path.exists(self_path):
            t0 = time.time()
            ids_b = ctx.joint_ids([B])
            sw = build_swaps(ctx.facts, ids_b, "val", np.random.default_rng(seed), scfg["max_val_swaps"])
            curve = {}
            for lB in range(1, LB):
                V = swap_vectors(ctx, "self_swap", None, B, None, lB, None, sw)
                r = evaluate(ctx, model, tok, sw, lB, {"self_swap": V}, bs)
                curve[lB] = float(r["self_swap"][0].mean())
            best = max(curve, key=curve.get)
            dump(dict(recipient=B, n_swaps=len(sw), curve=curve, best_layer=best), self_path)
            ctx.log(f"[sweep] self-swap curve {B}: best L{best} {curve[best]:.3f} ({time.time() - t0:.0f}s)")
        for A in todo:
            t0 = time.time()
            LA = ctx.meta(A)["n_layers"]
            joint = ctx.joint_ids([A, B])
            train = {i for i in joint if ctx.facts[i]["split"] == "train"}
            sw = build_swaps(ctx.facts, joint, "val", np.random.default_rng(seed + 1), scfg["max_val_swaps"])
            gA = layer_grid(LA, scfg["steps"][A], scfg["max_frac_depth"])
            gB = layer_grid(LB, scfg["steps"][B], scfg["max_frac_depth"])
            grid = {}

            def run_cells(cells):
                for lB in sorted({c[1] for c in cells}):
                    conds = {}
                    for (lA, lB2) in cells:
                        if lB2 == lB:
                            conds[f"t{lA}"] = swap_vectors(ctx, "transfer", A, B, lA, lB, train, sw, seed)
                    res = evaluate(ctx, model, tok, sw, lB, conds, bs)
                    for key, (hit, _, _) in res.items():
                        grid[(int(key[1:]), lB)] = float(hit.mean())

            run_cells([(a, b) for a in gA for b in gB])
            a0, b0 = max(grid, key=grid.get)
            r = scfg["refine"]
            near = [(a, b) for a in range(max(1, a0 - r), min(LA - 1, a0 + r) + 1)
                    for b in range(max(1, b0 - r), min(LB - 1, b0 + r) + 1) if (a, b) not in grid]
            run_cells(near)
            lA, lB = max(grid, key=grid.get)
            # validation-time diagnostics at the chosen cell (controls + self-swap), for debugging only
            conds = {k: swap_vectors(ctx, k, A, B, lA, lB, train, sw, seed)
                     for k in ["no_patch", "self_swap", "transfer"] + CONTROLS}
            res = evaluate(ctx, model, tok, sw, lB, conds, bs)
            diag = {k: dict(acc=float(v[0].mean()), kept_orig=float(v[1].mean())) for k, v in res.items()}
            examples = [dict(prompt=ctx.facts[s]["prompt"], target=ctx.facts[t]["answer"], orig=ctx.facts[s]["answer"],
                             **{k: res[k][2][i] for k in res}) for i, (s, t) in enumerate(sw[:25])]
            dump(dict(donor=A, recipient=B, n_train=len(train), n_val_swaps=len(sw), grid_A=gA, grid_B=gB,
                      grid={f"{a},{b}": v for (a, b), v in grid.items()}, chosen=[lA, lB],
                      chosen_frac_depth=[lA / LA, lB / LB], val_diag=diag, examples=examples),
                 ctx.path("sweep", f"{A}__{B}.json"))
            ctx.log(f"[sweep] {A}->{B}: n_train={len(train)} val={len(sw)} best (L{lA},L{lB}) "
                    + " ".join(f"{k}={v['acc']:.3f}" for k, v in diag.items()) + f" ({time.time() - t0:.0f}s)")
        del model


def _summarise(hits, groups, n_boot, seed):
    return bootstrap_mean_ci(hits, groups, n_boot=n_boot, seed=seed)


def stage_test(ctx):
    ms = ctx.cfg["models"]
    seed = ctx.cfg["seed"]
    bs = ctx.cfg["patch_batch_size"]
    os.makedirs(ctx.path("test"), exist_ok=True)
    for B in ms:
        todo = [A for A in ms if A != B and not os.path.exists(ctx.path("test", f"{A}__{B}.json"))]
        if not todo:
            continue
        model, tok = models.load(B)
        ctx._cur_meta = ctx.meta(B)
        with open(ctx.path("sweep", f"selfswap__{B}.json")) as f:
            best_self = json.load(f)["best_layer"]
        for A in todo:
            t0 = time.time()
            with open(ctx.path("sweep", f"{A}__{B}.json")) as f:
                lA, lB = json.load(f)["chosen"]
            joint = ctx.joint_ids([A, B])
            train = {i for i in joint if ctx.facts[i]["split"] == "train"}
            sw = build_swaps(ctx.facts, joint, "test", np.random.default_rng(seed + 2))
            conds = {k: swap_vectors(ctx, k, A, B, lA, lB, train, sw, seed)
                     for k in ["no_patch", "self_swap", "transfer", "transfer_ls_scale"] + CONTROLS}
            res = evaluate(ctx, model, tok, sw, lB, conds, bs)
            res_best = evaluate(ctx, model, tok, sw, best_self,
                                {"self_swap_bestlayer": swap_vectors(ctx, "self_swap", A, B, lA, best_self, train, sw)}, bs)
            res.update(res_best)
            dump(dict(donor=A, recipient=B, layers=[lA, lB], self_best_layer=best_self, n_train=len(train),
                      swaps=sw, hits={k: v[0].astype(int).tolist() for k, v in res.items()},
                      kept_orig={k: v[1].astype(int).tolist() for k, v in res.items()},
                      conts={k: v[2] for k, v in res.items()}),
                 ctx.path("test", f"{A}__{B}.json"))
            ctx.log(f"[test] {A}->{B} n={len(sw)} " + " ".join(f"{k}={v[0].mean():.3f}" for k, v in res.items())
                    + f" ({time.time() - t0:.0f}s)")
        del model


def stage_extras(ctx):
    """PCA truncation, chained maps, mKNN-chosen layers. Test split, chosen layers fixed by the sweep."""
    ms = ctx.cfg["models"]
    seed = ctx.cfg["seed"]
    bs = ctx.cfg["patch_batch_size"]
    ecfg = ctx.cfg["extras"]
    os.makedirs(ctx.path("extras"), exist_ok=True)
    for B in ms:
        model = None
        for A in [a for a in ms if a != B]:
            out_path = ctx.path("extras", f"{A}__{B}.json")
            if os.path.exists(out_path):
                continue
            if model is None:
                model, tok = models.load(B)
                ctx._cur_meta = ctx.meta(B)
            t0 = time.time()
            with open(ctx.path("sweep", f"{A}__{B}.json")) as f:
                sweep = json.load(f)
            lA, lB = sweep["chosen"]
            joint = ctx.joint_ids([A, B])
            train = np.array(sorted(i for i in joint if ctx.facts[i]["split"] == "train"))
            sw = build_swaps(ctx.facts, joint, "test", np.random.default_rng(seed + 2))
            src = np.array([t for _, t in sw])
            SA, SB = ctx.states(A), ctx.states(B)
            out = dict(donor=A, recipient=B, layers=[lA, lB], n=len(sw))
            # PCA truncation
            conds = {}
            for k in ecfg["pca_ks"]:
                if k <= min(SA.shape[2], SB.shape[2], len(train)):
                    m = align.fit_pca_procrustes(SA[lA][train], SB[lB][train], k)
                    conds[f"pca{k}"] = m(SA[lA][src].astype(np.float64))
            res = evaluate(ctx, model, tok, sw, lB, conds, bs)
            out["pca"] = {k: v[0].astype(int).tolist() for k, v in res.items()}
            # mKNN-chosen layers (on a train subsample) vs transfer
            rng = np.random.default_rng(seed)
            sub = rng.choice(train, size=min(1000, len(train)), replace=False)
            mk = {}
            for key in sweep["grid"]:
                a, b = map(int, key.split(","))
                mk[key] = mknn(SA[a][sub].astype(np.float64), SB[b][sub].astype(np.float64), k=10)
            ka, kb = map(int, max(mk, key=mk.get).split(","))
            V = swap_vectors(ctx, "transfer", A, B, ka, kb, set(train.tolist()), sw, seed)
            r = evaluate(ctx, model, tok, sw, kb, {"mknn_layers": V}, bs)
            out["mknn"] = dict(grid=mk, chosen=[ka, kb], hits=r["mknn_layers"][0].astype(int).tolist())
            # chains A -> C -> B  (C = middle model), endpoints at the direct pair's chosen layers;
            # middle layer = the recipient layer chosen for the A->C pair (as in Plato's Key)
            out["chains"] = {}
            if ecfg.get("chains"):
                for C in [c for c in ms if c not in (A, B)]:
                    with open(ctx.path("sweep", f"{A}__{C}.json")) as f:
                        lC = json.load(f)["chosen"][1]
                    j3 = ctx.joint_ids([A, B, C])
                    tr_ac = np.array(sorted(i for i in ctx.joint_ids([A, C]) if ctx.facts[i]["split"] == "train"))
                    tr_cb = np.array(sorted(i for i in ctx.joint_ids([C, B]) if ctx.facts[i]["split"] == "train"))
                    sw3 = build_swaps(ctx.facts, j3, "test", np.random.default_rng(seed + 3))
                    src3 = np.array([t for _, t in sw3])
                    SC = ctx.states(C)
                    m_ac = align.fit_procrustes(SA[lA][tr_ac], SC[lC][tr_ac])
                    m_cb = align.fit_procrustes(SC[lC][tr_cb], SB[lB][tr_cb])
                    chain = align.compose(m_ac, m_cb)
                    direct = align.fit_procrustes(SA[lA][train], SB[lB][train])
                    SA, SB = ctx.states(A), ctx.states(B)
                    r = evaluate(ctx, model, tok, sw3, lB, {"chain": chain(SA[lA][src3].astype(np.float64)),
                                                           "direct": direct(SA[lA][src3].astype(np.float64))}, bs)
                    out["chains"][C] = dict(mid_layer=lC, n=len(sw3), chain=r["chain"][0].astype(int).tolist(),
                                            direct=r["direct"][0].astype(int).tolist())
            dump(out, out_path)
            ctx.log(f"[extras] {A}->{B} " + " ".join(f"{k}={np.mean(v):.3f}" for k, v in out["pca"].items())
                    + f" mknn{out['mknn']['chosen']}={np.mean(out['mknn']['hits']):.3f}"
                    + "".join(f" chain via {c}: {np.mean(v['chain']):.3f}/{np.mean(v['direct']):.3f}" for c, v in out["chains"].items())
                    + f" ({time.time() - t0:.0f}s)")
        if model is not None:
            del model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/m1.yaml")
    ap.add_argument("--stages", default="data,extract,select,sweep,test,extras,report")
    ap.add_argument("--run-dir", default=None)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    run_dir = args.run_dir or os.path.join(ROOT, "runs", f"{cfg['date']}_{cfg['name']}")
    os.makedirs(run_dir, exist_ok=True)
    log = Logger(os.path.join(run_dir, "log.txt"))
    stages = args.stages.split(",")
    ctx = Ctx(cfg, run_dir, log)
    if "data" in stages:
        stage_data(ctx)
    make_run_dir(cfg, run_dir)
    ctx.facts = cf.read_jsonl(os.path.join(ROOT, cfg["dataset"]["facts_path"]))
    assert cf.sha256_file(os.path.join(ROOT, cfg["dataset"]["facts_path"])) == cfg["dataset"]["facts_sha256"]
    assert all(f["id"] == i for i, f in enumerate(ctx.facts))
    for st, fn in [("extract", stage_extract), ("select", stage_select), ("sweep", stage_sweep),
                   ("test", stage_test), ("extras", stage_extras)]:
        if st in stages:
            log(f"=== stage {st}")
            fn(ctx)
    if "report" in stages:
        from experiments.m1_report import report
        report(ctx)


if __name__ == "__main__":
    main()
