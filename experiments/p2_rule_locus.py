"""Step 3a: where does an in-context rule live? Layer x position activation patching within one model.

Each item has two prompts of identical token length: CLEAN (rule) and FLIPPED (twin rule with the
outcomes swapped), followed by the same query. Behaviour metric at the last position:
    M = log p(first token of clean answer) - log p(first token of flipped answer).
Denoising patch: run FLIPPED, replace hidden_states[l] at position(s) S with
    h_flip + alpha * (h_clean - h_flip)            (alpha=1: full clean state)
Normalised effect E = (M_patched - M_flip) / (M_clean - M_flip); 0 = no effect, 1 = full restoration.
Only items with M_clean - M_flip >= min_gap (behaviour actually depends on the rule) are used.

Position groups (from tokenisation): 'diff' = rule tokens that differ between twins, 'rule_rest' =
other rule tokens after the first difference, 'query' = query tokens except the last, 'last'.
Tokens before the first difference have identical states (effect must be exactly 0: sanity check).

Controls (per layer x group, same hook): sham (alpha=0, must be exactly 0), random direction
(h_flip + ||delta_p|| * u_p, u_p random unit, per position), isotropic noise (norm = mean ||delta|| over
the group, added at every group position), and dose-response alpha in {0.25, 0.5, 1, 1.5, 2}.

    python3 -m experiments.p2_rule_locus --config configs/p2_rule_locus.yaml [--models m1,m2]
"""
from __future__ import annotations

import argparse
import weakref
import contextlib
import os
import time
from collections import defaultdict

import numpy as np
import torch
import yaml

from lab import models
from lab.data.rules import all_items
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GROUPS = ("diff", "rule_rest", "query", "last")


@contextlib.contextmanager
def replace_states(model, layer, mask, new):
    """mask: bool [B, T]; new: [B, T, d]. Sets hidden_states[layer][mask] = new[mask] (full-seq forward)."""
    mod = models.hook_module(model, layer)

    def hook(module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        hs = hs.clone()
        hs[mask] = new[mask].to(hs.dtype).to(hs.device)
        return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs

    h = mod.register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


def last_logprobs(model, ids):
    """Log-probs at the last position with the unembedding in float32 (bf16 logits are quantised at
    ~0.1 nats for |logit|~16, which is the size of the effects being measured)."""
    h = model.base_model(input_ids=ids).last_hidden_state[:, -1].float()  # final norm already applied
    return torch.log_softmax(_logit_transform(model, h @ w32(model).T), -1)


def _logit_transform(model, z):
    """Apply the model's own post-unembedding transform, which the plain h @ W^T skips (D-046):
    Gemma-2 final-logit soft-capping (cap * tanh(z / cap)); Granite logits_scaling (z / s).
    No-op for models without these config fields (all models used before 2026-12-15)."""
    cfg = model.config
    cap = getattr(cfg, "final_logit_softcapping", None)
    if cap:
        z = cap * torch.tanh(z / cap)
    s = getattr(cfg, "logits_scaling", None)
    if s and s != 1:
        z = z / s
    return z


_W32 = {}


def w32(model):
    """fp32 copy of the unembedding, cached for the current model. Keyed by a weak reference, not id(model):
    after `del model` a newly loaded model can get the same id and would silently reuse the old matrix (bug found
    2026-12-13 04:08, see FINDINGS)."""
    ref = _W32.get("ref")
    if ref is None or ref() is not model:
        _W32.clear()
        _W32["ref"] = weakref.ref(model)
        _W32["w"] = model.get_output_embeddings().weight.float()
    return _W32["w"]


def pair_items(items):
    """(clean, flipped) twins: same rule, label pair, entity, split."""
    by = defaultdict(dict)
    for it in items:
        by[(it["family"], it["rule"], it["labels"], it["entity"], it["split"])][it["flipped"]] = it
    return [(d[False], d[True]) for d in by.values() if False in d and True in d]


def answer_split(tok, a_clean, a_flip):
    """Shared answer prefix (appended to the prompt) and the first differing token of each answer.
    Needed because e.g. Qwen tokenises ' 7' as ['Ġ', '7']."""
    c = tok(" " + a_clean, add_special_tokens=False)["input_ids"]
    f = tok(" " + a_flip, add_special_tokens=False)["input_ids"]
    k = 0
    while k < min(len(c), len(f)) and c[k] == f[k]:
        k += 1
    if k == min(len(c), len(f)):
        return None
    return c[:k], c[k], f[k]


def segment(tok, clean, flip):
    """Token ids for both prompts and a group label per position, or None if lengths differ."""
    ic, if_ = models.encode(tok, clean["rule_text"] + clean["query"]), models.encode(tok, flip["rule_text"] + flip["query"])
    if len(ic) != len(if_):
        return None
    n_rule = len(models.encode(tok, clean["rule_text"]))
    diff = [i for i in range(len(ic)) if ic[i] != if_[i]]
    if not diff or max(diff) >= n_rule:
        return None
    first = diff[0]
    lab = []
    for i in range(len(ic)):
        if i == len(ic) - 1:
            lab.append("last")
        elif i in diff:
            lab.append("diff")
        elif i < first:
            lab.append("pre")
        elif i < n_rule:
            lab.append("rule_rest")
        else:
            lab.append("query")
    return ic, if_, lab


@torch.no_grad()
def run_model(name, pairs, cfg, log):
    model, tok = models.load(name)
    dev = next(model.parameters()).device
    L = models.n_layers(model)
    # HF hidden_states[L] is post final-norm, not the output of the last block's hook -> cap at L-1
    layers = sorted(set(min(int(round(f * L)), L - 1) for f in cfg["layer_fracs"]))
    rng = np.random.default_rng(cfg["seed"])
    recs = []
    for pi, (c, f) in enumerate(pairs):
        seg = segment(tok, c, f)
        if seg is None:
            continue
        ic, if_, lab = seg
        sp = answer_split(tok, c["answer"], f["answer"])
        if sp is None:
            continue
        pre_ans, a_c, a_f = sp
        ic, if_ = ic + pre_ans, if_ + pre_ans
        if pre_ans:  # old last position and all but the final answer-prefix token become 'query'
            lab = lab[:-1] + ["query"] * len(pre_ans) + ["last"]
        ids = torch.tensor([ic, if_], device=dev)
        out = model.base_model(input_ids=ids, output_hidden_states=True)
        lp = torch.log_softmax(out.last_hidden_state[:, -1].float() @ w32(model).T, -1)
        Mc, Mf = float(lp[0, a_c] - lp[0, a_f]), float(lp[1, a_c] - lp[1, a_f])
        gap = Mc - Mf
        rec = dict(key=f"{c['family']}/{c['rule']}", labels=c["labels"], entity=c["entity"], M_clean=Mc,
                   M_flip=Mf, gap=gap, groups=lab, used=bool(gap >= max(cfg["min_gap"], 1e-3)))
        if not rec["used"]:
            recs.append(rec)
            continue
        T = len(ic)
        hs = out.hidden_states  # (L+1) x [2, T, d]
        eff_pos = np.full((len(layers), T), np.nan)
        eff_grp = {}
        for li, l in enumerate(layers):
            hc, hf = hs[l][0], hs[l][1]
            delta = hc - hf
            # (1) per-position full patches (alpha=1): batch of T rows, row p patches position p
            # plus one unpatched reference row: bf16 logits drift with batch shape, so the baseline
            # M_flip is taken inside the same batch (otherwise ~3% of the gap appears as spurious effect)
            mask = torch.cat([torch.eye(T, dtype=torch.bool, device=dev),
                              torch.zeros(1, T, dtype=torch.bool, device=dev)])
            new = hc.expand(T + 1, T, -1)
            with replace_states(model, l, mask, new):
                lpp = last_logprobs(model, ids[1:].expand(T + 1, T))
            mm = (lpp[:, a_c] - lpp[:, a_f]).cpu().numpy()
            eff_pos[li] = (mm[:T] - mm[T]) / gap
            # (2) group patches with controls and dose
            rows, tags = [], []
            for g in ("pre",) + GROUPS:
                gm = torch.tensor([x == g for x in lab], device=dev)
                if not gm.any():
                    continue
                for alpha in [0.0] + list(cfg["alphas"]):
                    rows.append((gm, hf + alpha * delta)); tags.append((g, f"alpha{alpha:g}"))
                nrm = delta.norm(dim=-1, keepdim=True)
                for r in range(cfg["n_random"]):
                    u = torch.tensor(rng.standard_normal(delta.shape), dtype=hf.dtype, device=dev)
                    u = u / u.norm(dim=-1, keepdim=True)
                    rows.append((gm, hf + nrm * u)); tags.append((g, f"randdir{r}"))
                    z = torch.tensor(rng.standard_normal(delta.shape), dtype=hf.dtype, device=dev)
                    z = z / z.norm(dim=-1, keepdim=True) * nrm[gm].float().mean().to(hf.dtype)
                    rows.append((gm, hf + z)); tags.append((g, f"noise{r}"))
            rows.append((torch.zeros(T, dtype=torch.bool, device=dev), hf)); tags.append(("ref", "ref"))
            B = len(rows)
            mask = torch.stack([r[0] for r in rows])
            new = torch.stack([r[1] for r in rows])
            with replace_states(model, l, mask, new):
                lpg = last_logprobs(model, ids[1:].expand(B, T))
            mm = (lpg[:, a_c] - lpg[:, a_f]).cpu().numpy()
            e = (mm - mm[-1]) / gap
            rec.setdefault("ref_drift", []).append(float((mm[-1] - Mf) / gap))
            for (g, t), v in zip(tags[:-1], e[:-1]):
                eff_grp[f"{l}|{g}|{t}"] = float(v)
        rec.update(layers=layers, eff_pos=eff_pos.tolist(), eff_grp=eff_grp)
        recs.append(rec)
        if pi % 10 == 0:
            log(f"[locus] {name} {pi}/{len(pairs)} {rec['key']} gap {gap:.2f}")
    del model
    return dict(model=name, n_layers=L, layers=layers, items=recs)


def summarise(res):
    """Mean effect per (rule key, layer, group, condition) over used items; randdir/noise pooled."""
    acc = defaultdict(list)
    for r in res["items"]:
        if not r["used"]:
            continue
        for k, v in r["eff_grp"].items():
            l, g, t = k.split("|")
            t = "randdir" if t.startswith("randdir") else "noise" if t.startswith("noise") else t
            acc[(r["key"], l, g, t)].append(v)
    out = defaultdict(dict)
    for (key, l, g, t), v in acc.items():
        out[key][f"{l}|{g}|{t}"] = dict(mean=float(np.mean(v)), sd=float(np.std(v)), n=len(v))
    used = defaultdict(int); tot = defaultdict(int)
    for r in res["items"]:
        tot[r["key"]] += 1; used[r["key"]] += r["used"]
    return dict(cells=out, n_used=dict(used), n_total=dict(tot))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_rule_locus.yaml")
    ap.add_argument("--models", default=None)
    ap.add_argument("--limit", type=int, default=None, help="debug: pairs per rule")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.models:
        cfg["models"] = a.models.split(",")
    run = os.path.join(ROOT, "runs", cfg["name"] + ("-debug" if a.limit else ""))
    make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    items = [i for i in all_items(cfg["seed"]) if i["split"] in cfg["splits"]
             and f"{i['family']}/{i['rule']}" in cfg["rules"]]
    pairs = pair_items(items)
    cap = a.limit or cfg.get("max_pairs_per_rule")
    if cap:
        k = defaultdict(int); sel = []
        for p in pairs:
            key = f"{p[0]['family']}/{p[0]['rule']}"
            if k[key] < cap:
                sel.append(p); k[key] += 1
        pairs = sel
    log(f"[locus] {len(pairs)} twin pairs, rules {cfg['rules']}")
    for m in cfg["models"]:
        path = os.path.join(run, f"{m.replace(':', '_')}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        res = run_model(m, pairs, cfg, log)
        res["summary"] = summarise(res)
        dump(res, path)
        log(f"[locus] {m} done in {time.time() - t0:.0f}s; used {res['summary']['n_used']}")
