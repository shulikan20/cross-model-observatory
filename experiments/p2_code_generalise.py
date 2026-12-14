"""A-gen (Block A): does the late rule-identity code generalise beyond the format it was taken from?
FINDINGS 2026-12-14 A-gen expectations.

Within each model B: code_R = B's own mean (clean - flipped) state difference over TRAIN twins of rule R, at
layer round(f*L), per query position aligned from the END (positions after the rule text, through the answer
prefix; the most common query length). On a target FLIPPED prompt we add alpha * code_R to the same number of
final positions (aligned from the end; fewer if the prompt's own segment is shorter) and read
    E = (M_patched - M_flip) / (M_clean - M_flip),  M = logp(clean answer token) - logp(flipped answer token).
Targets per rule, three distances from the source format:
  in       the same rule-format val twins ("In Zeta arithmetic, a ¶ b means ... So 7 ¶ 3 =")  (protocol control)
  new      the same contrast with a new symbol and wording ("In Kappa notation, x ◊ y stands for ... Then 7 ◊ 3 =")
  nl       the contrast in plain language, no invented operator ("Which is larger, 7 or 3? The answer is")
Controls: rand (per-position random direction, same norms as the code), other (another rule's code, same norm).

    python3 -m experiments.p2_code_generalise --config configs/p2_code_generalise.yaml
"""
import argparse
import os
import time
from collections import Counter

import numpy as np
import torch
import yaml

from experiments.p2_rule_locus import answer_split, last_logprobs, replace_states
from experiments.p2_stitch import all_states, build_pairs, layer_for
from lab import models
from lab.runs import Logger, dump, make_run_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
qpos = lambda p: list(range(len(p["ic"]) - len(p["after"]) + len(p["rest"]), len(p["ic"])))

# clean / flipped wording per rule for the 'new' and 'nl' targets; answers from the rule functions
NEW = {"maxmin": ("the larger of x and y", "the smaller of x and y"),
       "opswap": ("x + y", "x * y"),
       "pk5": ("x + y + 5", "x + y - 5"),
       "sqswap": ("x * x + y", "x + y * y")}
NL = {"maxmin": ("Which number is larger, {a} or {b}? The answer is", "Which number is smaller, {a} or {b}? The answer is"),
      "opswap": ("{a} plus {b} equals", "{a} times {b} equals"),
      "pk5": ("{a} plus {b} plus 5 equals", "{a} plus {b} minus 5 equals"),
      "sqswap": ("{a} squared plus {b} equals", "{a} plus {b} squared equals")}
# 2026-12-14 (A-gen2): everyday comparisons for the maxmin code; (low item, high item, "more" word, "less" word)
OBJ = [("mouse", "elephant", "bigger", "smaller"), ("ant", "horse", "bigger", "smaller"), ("cat", "whale", "bigger", "smaller"),
       ("pebble", "mountain", "bigger", "smaller"), ("cup", "bathtub", "bigger", "smaller"), ("coin", "car", "bigger", "smaller"),
       ("feather", "brick", "heavier", "lighter"), ("leaf", "piano", "heavier", "lighter"), ("pencil", "fridge", "heavier", "lighter"),
       ("apple", "truck", "heavier", "lighter"), ("snail", "cheetah", "faster", "slower"), ("turtle", "rabbit", "faster", "slower"),
       ("bicycle", "airplane", "faster", "slower"), ("child", "giraffe", "taller", "shorter"), ("bush", "tree", "taller", "shorter"),
       ("chair", "skyscraper", "taller", "shorter"), ("minute", "year", "longer", "shorter"), ("day", "century", "longer", "shorter")]
FN = {"maxmin": (max, min), "opswap": (lambda a, b: a + b, lambda a, b: a * b),
      "pk5": (lambda a, b: a + b + 5, lambda a, b: a + b - 5),
      "sqswap": (lambda a, b: a * a + b, lambda a, b: a + b * b)}


# 2026-12-14 (H-047 held-out): new pairs, none shared with OBJ or the shots
OBJ_HELD = [("hamster", "bear", "bigger", "smaller"), ("button", "table", "bigger", "smaller"), ("grape", "pumpkin", "bigger", "smaller"),
            ("fly", "cow", "bigger", "smaller"), ("spoon", "boat", "bigger", "smaller"), ("bead", "wardrobe", "bigger", "smaller"),
            ("sock", "anvil", "heavier", "lighter"), ("balloon", "bus", "heavier", "lighter"), ("tissue", "sofa", "heavier", "lighter"),
            ("egg", "tractor", "heavier", "lighter"), ("worm", "horse", "faster", "slower"), ("sloth", "train", "faster", "slower"),
            ("boat", "rocket", "faster", "slower"), ("puppy", "lamppost", "taller", "shorter"), ("flower", "tower", "taller", "shorter"),
            ("toddler", "basketball player", "taller", "shorter"), ("second", "month", "longer", "shorter"), ("hour", "decade", "longer", "shorter")]
OBJ_SHOTS = "Q: Which is bigger, the dog or the bee? A: the dog\nQ: Which is lighter, the stone or the paper? A: the paper\n"


def obj_targets(tok, shots=False, pairs=None):
    """maxmin only: clean = 'Which is <more>, the X or the Y?' (answer: the high item), flipped = <less>."""
    out = []
    for lo, hi, more, less in (pairs or OBJ):
        for x, y in ((lo, hi), (hi, lo)):
            if shots:  # 2026-12-14 (A-gen2 v2): 2-shot prefix, because only 2-7 of 36 bare twins were followed
                pc = OBJ_SHOTS + f"Q: Which is {more}, the {x} or the {y}? A: the"
                pf = OBJ_SHOTS + f"Q: Which is {less}, the {x} or the {y}? A: the"
            else:
                pc = f"Which is {more}, the {x} or the {y}? The answer is the"
                pf = f"Which is {less}, the {x} or the {y}? The answer is the"
            sp = answer_split(tok, hi, lo)
            if sp is None:
                continue
            pre, ac, af = sp
            ic, if_ = models.encode(tok, pc) + pre, models.encode(tok, pf) + pre
            if len(ic) != len(if_):
                continue
            d0 = min(t for t in range(len(ic)) if ic[t] != if_[t])
            out.append(dict(ic=ic, if_=if_, a_c=ac, a_f=af, nseg=len(ic) - d0, ab=(x, y)))
    return out


def targets(tok, rule, kind, pairs_ab):
    if kind in ("obj", "obj2", "objheld"):
        return obj_targets(tok, kind != "obj", OBJ_HELD if kind == "objheld" else None) if rule == "maxmin" else []
    out = []
    fc, ff = FN[rule]
    for a, b in pairs_ab:
        c, f = fc(a, b), ff(a, b)
        if c == f or c < 0 or f < 0:
            continue
        if kind == "new":
            pc = f"In Kappa notation, x ◊ y stands for {NEW[rule][0]}. Then {a} ◊ {b} ="
            pf = f"In Kappa notation, x ◊ y stands for {NEW[rule][1]}. Then {a} ◊ {b} ="
            tail = f" Then {a} ◊ {b} ="
        else:
            pc, pf = NL[rule][0].format(a=a, b=b), NL[rule][1].format(a=a, b=b)
            tail = None
        sp = answer_split(tok, str(c), str(f))
        if sp is None:
            continue
        pre, ac, af = sp
        ic, if_ = models.encode(tok, pc) + pre, models.encode(tok, pf) + pre
        if len(ic) != len(if_):
            continue
        # own segment: for 'new', the query tail + prefix; for 'nl', from the first differing token to the end
        if tail is not None:
            nseg = len(models.encode(tok, tail)) + len(pre)
        else:
            d0 = min(t for t in range(len(ic)) if ic[t] != if_[t])
            nseg = len(ic) - d0
        out.append(dict(ic=ic, if_=if_, a_c=ac, a_f=af, nseg=nseg, ab=(a, b)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p2_code_generalise.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    run = os.path.join(ROOT, "runs", cfg["name"]); make_run_dir(cfg, run)
    log = Logger(os.path.join(run, "log.txt"))
    rules = cfg["rules"]
    tcfg = dict(cfg, splits=["train"], rules=[f"operator/{r}" for r in rules], max_pairs_per_rule=cfg["max_train_pairs_per_rule"])
    vcfg = dict(cfg, splits=["val"], rules=[f"operator/{r}" for r in rules], max_pairs_per_rule=cfg["max_pairs_per_rule"])
    ab = [(x, y) for x in range(1, 10) for y in range(1, 10) if x != y]
    rng = np.random.default_rng(cfg["seed"])
    perm = rng.permutation(len(ab))
    if cfg.get("heldout_ab"):  # 2026-12-14 (H-046): the (a, b) pairs NOT used by the explore run (same seed's first n_ab)
        ab = [ab[i] for i in perm[cfg["n_ab"]: 2 * cfg["n_ab"]]]
    else:
        ab = [ab[i] for i in perm[: cfg["n_ab"]]]
    for m in cfg["models"]:
        path = os.path.join(run, f"{m}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        model, tok = models.load(m); dev = next(model.parameters()).device; L = models.n_layers(model)
        tp, vp = build_pairs(tcfg, tok), build_pairs(vcfg, tok)
        lays = {f: layer_for(L, f) for f in cfg["fracs"]}
        TC = all_states(model, tok, [p["ic"] for p in tp], sorted(set(lays.values())))
        TF = all_states(model, tok, [p["if_"] for p in tp], sorted(set(lays.values())))
        code = {}
        for f, l in lays.items():
            for r in rules:
                idx = [i for i, p in enumerate(tp) if p["key"] == f"operator/{r}"]
                n = Counter(len(qpos(tp[i])) for i in idx).most_common(1)[0][0]
                D = [(TC[i][l] - TF[i][l])[qpos(tp[i])] for i in idx if len(qpos(tp[i])) == n]
                code[(f, r)] = np.mean(D, 0).astype(np.float64)  # [n_pos, d], aligned from the end
        T = {r: dict(**{"in": [dict(ic=p["ic"], if_=p["if_"], a_c=p["a_c"], a_f=p["a_f"], nseg=len(qpos(p)), ab=None)
                                for p in vp if p["key"] == f"operator/{r}"]},
                     **{k: targets(tok, r, k, ab) for k in cfg.get("kinds", ["new", "nl"])}) for r in rules}

        def margin(ids, pr, layer=None, P=None, vecs=None):
            x = torch.tensor([ids], device=dev)
            if layer is None:
                lp = last_logprobs(model, x)[0]
            else:
                Tn = len(ids); mask = torch.zeros(1, Tn, dtype=torch.bool); mask[0, P] = True
                new = torch.zeros(1, Tn, vecs.shape[1]); new[0, P] = torch.tensor(vecs, dtype=torch.float32)
                with replace_states(model, layer, mask.to(dev), new.to(dev)):
                    lp = last_logprobs(model, x)[0]
            return float(lp[pr[0]] - lp[pr[1]])
        rows = []
        for r in rules:
            for kind, items in T[r].items():
                for it in items:
                    pr = (it["a_c"], it["a_f"])
                    Mc, Mf = margin(it["ic"], pr), margin(it["if_"], pr)
                    row = dict(rule=r, kind=kind, ab=it["ab"], Mc=Mc, Mf=Mf, used=Mc - Mf >= cfg["min_gap"])
                    if not row["used"]:
                        rows.append(row); continue
                    base_states = all_states(model, tok, [it["if_"]], sorted(set(lays.values())))[0]
                    for f, l in lays.items():
                        C = code[(f, r)]
                        k = min(len(C), it["nseg"])
                        P = list(range(len(it["if_"]) - k, len(it["if_"])))
                        cv = C[-k:]
                        others = [q for q in rules if q != r]
                        o = code[(f, others[int(rng.integers(len(others)))])]
                        ov = o[-min(len(o), k):]
                        if len(ov) < k:
                            ov = np.vstack([np.zeros((k - len(ov), ov.shape[1])), ov])
                        ov = ov * (np.linalg.norm(cv) / (np.linalg.norm(ov) + 1e-12))
                        u = rng.standard_normal(cv.shape); u = u / np.linalg.norm(u, axis=1, keepdims=True) * np.linalg.norm(cv, axis=1, keepdims=True)
                        base = base_states[l][P].astype(np.float64)
                        row[f"k|{f}"] = k
                        for nm, dl in (("code", cv), ("other", ov), ("rand", u)):
                            for al in cfg["alphas"]:
                                row[f"{nm}|{f}|{al:g}"] = (margin(it["if_"], pr, l, P, base + al * dl) - Mf) / (Mc - Mf)
                    rows.append(row)
            log(f"[agen] {m} {r} done ({time.time() - t0:.0f}s)")
        dump(dict(model=m, rows=rows), path)
        del model
    log("[agen] done")


if __name__ == "__main__":
    main()
