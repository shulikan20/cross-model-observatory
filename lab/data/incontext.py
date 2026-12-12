"""Facts taught in context (backlog 3). Data labels only:
  true            real CounterFact subject, its true answer stated in context
  counterfactual  real subject, CounterFact's false target stated in context
  invented        made-up subject (random syllable name), a real answer of that relation stated in context
Prompt given to the teacher model:  "<template filled with answer>. <template query>"
Query given to the student model:   "<template query>"   (no context)
"""
from __future__ import annotations

import json

import numpy as np

from .counterfact import CANONICAL_TEMPLATES, leaks

SYL = ["ka", "lo", "ver", "min", "dra", "tos", "bel", "qui", "zan", "mor", "ent", "sal", "vik", "ora", "pel",
       "dun", "rah", "tis", "gol", "fen", "jor", "nak", "ul", "bre", "sko", "len", "var", "tem", "ix", "or"]
KIND = {"P27": "person", "P937": "person", "P20": "person", "P101": "person", "P159": "org", "P178": "product",
        "P176": "product", "P37": "place", "P36": "place", "P17": "place", "P364": "work", "P495": "work", "P740": "org"}
SUFFIX = {"org": ["Group", "Holdings", "Systems", "Industries"], "product": ["", " 200", " X", " Pro"],
          "work": ["", "", "", ""], "place": ["", "", "", ""], "person": ["", "", "", ""]}


def _word(rng, n):
    w = "".join(SYL[rng.integers(len(SYL))] for _ in range(n))
    return w.capitalize()


def invented_name(kind, rng):
    if kind == "person":
        return f"{_word(rng, 2)} {_word(rng, 3)}"
    if kind == "org":
        return f"{_word(rng, 3)} {SUFFIX['org'][rng.integers(4)]}"
    if kind == "product":
        return f"{_word(rng, 3)}{SUFFIX['product'][rng.integers(4)]}"
    if kind == "work":
        return f"The {_word(rng, 2)} {_word(rng, 2)}"
    return _word(rng, 3) + "ia"


def build(facts, raw_path, relations, n_per_label_rel, seed, answers_by_rel):
    """Return list of dicts(label, relation, subject, answer, context_prompt, query, subj_start, subj_end, ctx_subj_start, ctx_subj_end)."""
    rng = np.random.default_rng(seed)
    raw = {r["case_id"]: r for r in json.load(open(raw_path))}
    out = []

    def make(label, rel, subj, ans):
        t = CANONICAL_TEMPLATES[rel]
        q = t.format(subj)
        ctx_sentence = t.format(subj) + " " + ans + "."
        ctx = ctx_sentence + " " + q
        if leaks(ans, q):
            return None
        s0 = t.index("{}")
        c0 = len(ctx_sentence) + 1 + s0
        return dict(label=label, relation=rel, subject=subj, answer=ans, context_prompt=ctx, query=q,
                    subj_start=s0, subj_end=s0 + len(subj), ctx_subj_start=c0, ctx_subj_end=c0 + len(subj))

    for rel in relations:
        pool = [f for f in facts if f["relation"] == rel]  # caller passes one split (test, or val for debug)
        idx = rng.permutation(len(pool))[:n_per_label_rel]
        for i in idx:
            f = pool[i]
            for label, ans in [("true", f["answer"]), ("counterfactual", raw[f["case_id"]]["requested_rewrite"]["target_new"]["str"])]:
                x = make(label, rel, f["subject"], ans)
                if x:
                    x["fact_id"] = f["id"]
                    out.append(x)
        seen = set()
        while sum(1 for x in out if x["label"] == "invented" and x["relation"] == rel) < n_per_label_rel:
            name = invented_name(KIND.get(rel, "person"), rng)
            if name in seen:
                continue
            seen.add(name)
            x = make("invented", rel, name, answers_by_rel[rel][rng.integers(len(answers_by_rel[rel]))])
            if x:
                x["fact_id"] = -1
                out.append(x)
    return out
