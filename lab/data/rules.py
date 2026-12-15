"""Invented rules learned in context (phase 2, section D: rule transplantation).

Each item is a (rule text, query, answer, alternative answer) with a *flipped* twin: the same tokens with
the rule reversed, so the correct answer swaps. Clean vs flipped runs differ only at the rule's label
tokens, which gives clean activation-patching contrasts (logit difference answer - alternative).

Families:
  classify   property -> invented label ("every animal that can fly is called a blick ...")
  law        fictional physical law ("on planet Quor, metal objects fall up ...")
  operator   made-up arithmetic operator ("a # b means a + b + 1")
Entities are split into train / val / test by entity (held-out instances = rule transfer).
The 'basis' tag carries the nature/convention variable of the property the rule is about.
"""
from __future__ import annotations

import random

LABELS = [("blick", "dax"), ("wug", "fep"), ("zorp", "kiv")]
# Single-token labels (one token as " word" in all five phase-2 tokenizers; checked 2026-12-12). Added after
# the within-model transplant showed multi-token invented labels carry the rule on their FIRST sub-token,
# which word-final alignment across tokenisers cannot reach. Real words used as arbitrary labels, none of
# them an entity of any property list. Family 'classify1'.
LABELS_1TOK = [("kettle", "violin"), ("ladder", "lantern"), ("saddle", "ribbon")]

# (rule id, noun, property phrase, negated phrase, positives, negatives, basis)
PROPERTIES = [
    ("fly", "animal", "can fly", "cannot fly",
     ["eagle", "sparrow", "pigeon", "owl", "crow", "butterfly", "bee", "parrot", "seagull", "hawk", "duck", "swallow"],
     ["dog", "cow", "snake", "horse", "fish", "cat", "frog", "lion", "pig", "rabbit", "goat", "elephant"], "nature"),
    ("water", "animal", "lives in water", "lives on land",
     ["shark", "whale", "dolphin", "octopus", "jellyfish", "salmon", "tuna", "starfish", "squid", "seahorse", "trout", "eel"],
     ["lion", "cow", "dog", "horse", "rabbit", "goat", "fox", "tiger", "sheep", "camel", "zebra", "squirrel"], "nature"),
    ("metal", "object", "is made of metal", "is not made of metal",
     ["key", "coin", "nail", "spoon", "needle", "bell", "chain", "wire", "fork", "anchor", "sword", "screw"],
     ["pillow", "book", "sock", "candle", "apple", "rope", "towel", "sponge", "pencil", "blanket", "basket", "leaf"], "nature"),
    ("eurocap", "city", "is a capital in Europe", "is a capital outside Europe",
     ["Paris", "Berlin", "Rome", "Madrid", "Vienna", "Lisbon", "Warsaw", "Athens", "Dublin", "Prague", "Oslo", "Budapest"],
     ["Tokyo", "Cairo", "Lima", "Delhi", "Ottawa", "Nairobi", "Bangkok", "Canberra", "Beijing", "Seoul", "Brasilia", "Mexico City"],
     "convention"),
    ("euro", "country", "uses the euro", "does not use the euro",
     ["France", "Germany", "Italy", "Spain", "Greece", "Ireland", "Portugal", "Finland", "Austria", "Belgium", "Netherlands", "Slovakia"],
     ["Japan", "Brazil", "India", "Canada", "Mexico", "Egypt", "Norway", "Sweden", "Australia", "China", "Russia", "Turkey"],
     "convention"),
]

ARTICLE = lambda w: ("an " if w[0].lower() in "aeiou" else "a ") if w[0].islower() else ""  # noqa: E731


def _split(xs, seed):
    xs = list(xs)
    random.Random(seed).shuffle(xs)
    n = len(xs)
    return {"train": xs[: n // 2], "val": xs[n // 2: 3 * n // 4], "test": xs[3 * n // 4:]}


def classify_items(seed=0, labels=None, family="classify"):
    out = []
    for rid, noun, pos_p, neg_p, pos, neg, basis in PROPERTIES:
        sp, sn = _split(pos, seed), _split(neg, seed + 1)
        for li, (a, b) in enumerate(labels or LABELS):
            for flipped in (False, True):
                la, lb = (b, a) if flipped else (a, b)
                rule = (f"In the language of Vel, every {noun} that {pos_p} is called a {la}, "
                        f"and every {noun} that {neg_p} is called a {lb}.")
                for split in ("train", "val", "test"):
                    for ent, is_pos in [(e, True) for e in sp[split]] + [(e, False) for e in sn[split]]:
                        q = f" In Vel, {ARTICLE(ent)}{ent} is called a"
                        ans, alt = (la, lb) if is_pos else (lb, la)
                        out.append(dict(family=family, rule=rid, basis=basis, labels=li, flipped=flipped,
                                        split=split, entity=ent, positive=is_pos, rule_text=rule, query=q,
                                        answer=ans, alt=alt))
    return out


# fictional laws: (id, statement template with {a}/{b} for the two outcomes, query noun phrase, outcomes)
LAWS = [
    ("fall", "metal", "On the planet Quor, objects made of metal fall {a} and all other objects fall {b}.",
     " On Quor, when you drop {ent}, it falls", ("up", "down"), "nature"),
    ("color", "fly", "On the planet Quor, animals that can fly are {a} and all other animals are {b}.",
     " On Quor, {ent} is", ("blue", "green"), "nature"),
]


def law_items(seed=0):
    out = []
    props = {p[0]: p for p in PROPERTIES}
    for lid, prop, tmpl, qt, (o1, o2), basis in LAWS:
        _, noun, _, _, pos, neg, _ = props[prop]
        sp, sn = _split(pos, seed + 2), _split(neg, seed + 3)
        for flipped in (False, True):
            a, b = (o2, o1) if flipped else (o1, o2)
            rule = tmpl.format(a=a, b=b)
            for split in ("train", "val", "test"):
                for ent, is_pos in [(e, True) for e in sp[split]] + [(e, False) for e in sn[split]]:
                    ans, alt = (a, b) if is_pos else (b, a)
                    out.append(dict(family="law", rule=lid, basis=basis, labels=0, flipped=flipped, split=split,
                                    entity=ent, positive=is_pos, rule_text=rule,
                                    query=qt.format(ent=(ARTICLE(ent) + ent)), answer=ans, alt=alt))
    return out


def operator_items(seed=0):
    """a # b := a + b + k with k = +1 (clean) or -1 (flipped). Operands 1..9; pairs split by (a, b)."""
    pairs = [(a, b) for a in range(1, 10) for b in range(1, 10)]
    sp = _split(pairs, seed + 4)
    out = []
    for flipped in (False, True):
        k, kalt = (-1, 1) if flipped else (1, -1)
        sign = "+ 1" if k == 1 else "- 1"
        rule = f"In Zeta arithmetic, a # b means a + b {sign}."
        for split in ("train", "val", "test"):
            for a, b in sp[split]:
                out.append(dict(family="operator", rule="plusk", basis="convention", labels=0, flipped=flipped,
                                split=split, entity=f"{a}#{b}", positive=True, rule_text=rule,
                                query=f" So {a} # {b} =", answer=str(a + b + k), alt=str(a + b + kalt)))
    return out


def operator_sibling_items(seed=0):
    """Sibling operators (added 2026-12-13 for H-020): give the leave-one-rule-out ridge maps operator-family
    fitting texts. plus2: a & b := a + b +/- 2; times1: a % b := a * b +/- 1. Same twin logic as plusk."""
    pairs = [(a, b) for a in range(1, 10) for b in range(1, 10)]
    out = []
    for rid, sym, op, k0, off in (("plus2", "&", "+", 2, 5), ("times1", "%", "*", 1, 6)):
        sp = _split(pairs, seed + off)
        for flipped in (False, True):
            k = -k0 if flipped else k0
            sign = f"+ {k0}" if k > 0 else f"- {k0}"
            word = "a + b" if op == "+" else "a times b"
            rule = f"In Zeta arithmetic, a {sym} b means {word} {sign}."
            for split in ("train", "val", "test"):
                for a, b in sp[split]:
                    base = a + b if op == "+" else a * b
                    out.append(dict(family="operator", rule=rid, basis="convention", labels=0, flipped=flipped,
                                    split=split, entity=f"{a}{sym}{b}", positive=True, rule_text=rule,
                                    query=f" So {a} {sym} {b} =", answer=str(base + k), alt=str(base - k)))
    return out


CONTRAST_SPECS = (
    ("opswap", "|", 7, lambda a, b: a + b, lambda a, b: a * b, "a + b", "a * b"),
    ("ordswap", "!", 8, lambda a, b: 2 * a + b, lambda a, b: a + 2 * b, "2 * a + b", "a + 2 * b"))
FOOTPRINT_SPECS = (  # added 2026-12-13 for the footprint test (H-040); symbols unused elsewhere
    ("pk5", "§", 9, lambda a, b: a + b + 5, lambda a, b: a + b - 5, "a + b + 5", "a + b - 5"),
    ("off10", "°", 10, lambda a, b: a + b + 10, lambda a, b: a + b + 20, "a + b + 10", "a + b + 20"),
    ("maxmin", "¶", 11, lambda a, b: max(a, b), lambda a, b: min(a, b), "the larger of a and b", "the smaller of a and b"),
    ("sqswap", "†", 12, lambda a, b: a * a + b, lambda a, b: a + b * b, "a * a + b", "a + b * b"),
    ("tens", "‡", 13, lambda a, b: 10 * a + b, lambda a, b: 10 * b + a, "10 * a + b", "10 * b + a"),
    ("abab", "¤", 14, lambda a, b: a * b + a, lambda a, b: a * b + b, "a * b + a", "a * b + b"))


def _contrast(specs, seed):
    pairs = [(a, b) for a in range(1, 10) for b in range(1, 10)]
    out = []
    for rid, sym, off, fc, ff, wc, wf in specs:
        sp = _split(pairs, seed + off)
        for flipped in (False, True):
            rule = f"In Zeta arithmetic, a {sym} b means {wf if flipped else wc}."
            for split in ("train", "val", "test"):
                for a, b in sp[split]:
                    c, f = fc(a, b), ff(a, b)
                    if c == f or c < 0 or f < 0:
                        continue
                    ans, alt = (f, c) if flipped else (c, f)
                    out.append(dict(family="operator", rule=rid, basis="convention", labels=0, flipped=flipped,
                                    split=split, entity=f"{a}{sym}{b}", positive=True, rule_text=rule,
                                    query=f" So {a} {sym} {b} =", answer=str(ans), alt=str(alt)))
    return out


def operator_contrast_items(seed=0):
    """Operators whose twins differ in KIND, not in the sign of an offset (added 2026-12-13 for H-039).
    opswap: a | b := a + b (clean) vs a * b (flipped). ordswap: a ! b := 2 * a + b (clean) vs a + 2 * b (flipped).
    Opt-in only (all_items(contrast=True)) so that earlier runs' corpora and maps are unchanged."""
    return _contrast(CONTRAST_SPECS, seed)


def operator_footprint_items(seed=0):
    """Six more operator contrasts of varied size (H-040), opt-in via all_items(footprint=True)."""
    return _contrast(FOOTPRINT_SPECS, seed)


EDIT_SPECS = (  # added 2026-12-14 for A-edit: same computations as ordswap / tens / sqswap, other textual edit; opt-in
    ("ordvar", "¢", 15, lambda a, b: 2 * a + b, lambda a, b: a + 2 * b, "2 * a + b", "2 * b + a"),
    ("tenmove", "¥", 16, lambda a, b: 10 * a + b, lambda a, b: a + 10 * b, "10 * a + b", "a + 10 * b"),
    ("sqvar", "µ", 17, lambda a, b: a * a + b, lambda a, b: a + b * b, "a * a + b", "b * b + a"))


def operator_edit_items(seed=0):
    """A-edit variants (2026-12-14), opt-in via all_items(edit=True)."""
    return _contrast(EDIT_SPECS, seed)


PARA_SPECS = (  # added 2026-12-14 for A-para (D-036 item 5): other wordings of the maxmin and opswap computations; opt-in
    ("mm_fn", "♦", 23, lambda a, b: max(a, b), lambda a, b: min(a, b), "max(a, b)", "min(a, b)"),
    ("mm_big", "♣", 24, lambda a, b: max(a, b), lambda a, b: min(a, b), "whichever of a and b is bigger", "whichever of a and b is less"),
    ("op_word", "♠", 25, lambda a, b: a + b, lambda a, b: a * b, "a plus b", "a times b"),
    ("op_noun", "♥", 26, lambda a, b: a + b, lambda a, b: a * b, "the sum of a and b", "the product of a and b"))


NEG_SPECS = (  # added 2026-12-14 for A-neg: max/min worded through the OPPOSITE concept word; opt-in
    ("mm_not", "♤", 27, lambda a, b: max(a, b), lambda a, b: min(a, b), "whichever of a and b is not smaller", "whichever of a and b is not larger"),
    ("mm_notmin", "♡", 28, lambda a, b: max(a, b), lambda a, b: min(a, b), "whichever of a and b is not the minimum", "whichever of a and b is not the maximum"))


FACT_SPECS = (  # added 2026-12-14 for the rule-content factorial (D-041 item 2); opt-in
    # same function as maxmin, other PROCEDURE, and the concept word REVERSED relative to the function contrast
    ("mm_procw", "◇", 29, lambda a, b: max(a, b), lambda a, b: min(a, b), "a + b minus the smaller of a and b", "a + b minus the larger of a and b"),
    ("mm_procf", "○", 30, lambda a, b: max(a, b), lambda a, b: min(a, b), "a + b - min(a, b)", "a + b - max(a, b)"),
    # same OUTPUT SPACE as maxmin (one of the operands), different function (operand position)
    ("firstsec", "△", 31, lambda a, b: a, lambda a, b: b, "the first of a and b", "the second of a and b"),
    # RF-1b (added after RF-1, exploratory): conditional procedures; mm_condr pairs max with '<' (symbol reversed)
    ("mm_cond", "□", 32, lambda a, b: max(a, b), lambda a, b: min(a, b), "a if a > b, else b", "a if a < b, else b"),
    ("mm_condr", "▽", 33, lambda a, b: max(a, b), lambda a, b: min(a, b), "b if a < b, else a", "b if a > b, else a"))


def operator_fact_items(seed=0):
    """Rule-content factorial variants (2026-12-14), opt-in via all_items(fact=True)."""
    return _contrast(FACT_SPECS, seed)


def operator_neg_items(seed=0):
    """A-neg variants (2026-12-14), opt-in via all_items(neg=True)."""
    return _contrast(NEG_SPECS, seed)


def operator_para_items(seed=0):
    """A-para paraphrases (2026-12-14), opt-in via all_items(para=True)."""
    return _contrast(PARA_SPECS, seed)


# ---- RF-2 (D-042, 2026-12-15): what do the maxmin / firstsec codes encode? opt-in via all_items(order=True) ----
NAMES = ["Tom", "Ann", "Bob", "Sue", "Max", "Kim", "Joe", "Amy", "Dan", "Eve", "Sam", "Ben", "Meg", "Tim"]
# single-token as " word" in qwen1.5b/3b, smollm1.7b, olmo1b (checked 2026-12-15); size tiers, compared only if >= 2 apart
ANIMAL_TIERS = [["ant", "bee"], ["mouse", "rat", "frog"], ["cat", "fox"], ["dog", "pig", "sheep", "goat"],
                ["deer", "lion", "tiger"], ["horse", "cow", "bear", "camel"], ["elephant", "whale"]]


def _twins(rid, sym, items, wc, wf, ctx=lambda x: "", ans=None):
    """items: dict split -> list of (x, y, clean_answer, flipped_answer). Rule worded wc (clean) / wf (flipped)."""
    out = []
    for flipped in (False, True):
        for split, xs in items.items():
            for x, y, c, f in xs:
                rule = ctx((x, y)) + f"In Zeta notation, a {sym} b means {wf if flipped else wc}."
                a_, b_ = (f, c) if flipped else (c, f)
                out.append(dict(family="operator", rule=rid, basis="convention", labels=0, flipped=flipped, split=split,
                                entity=f"{x}{sym}{y}", positive=True, rule_text=rule, query=f" So {x} {sym} {y} =",
                                answer=str(a_), alt=str(b_)))
    return out


def operator_order_items(seed=0):
    rng = random.Random(seed + 40)
    out = []
    # names with coin counts stated in context (non-numeric candidates, numeric criterion)
    pairs = [(x, y) for x in NAMES for y in NAMES if x != y]
    rng.shuffle(pairs)
    coins, ties = {}, {}
    for i, (x, y) in enumerate(pairs):
        u, v = rng.sample(range(2, 10), 2)
        coins[(x, y)] = (u, v)
        ties[(x, y)] = (u, u)
    ctx_c = lambda xy: f"{xy[0]} has {coins[xy][0]} coins and {xy[1]} has {coins[xy][1]} coins. "  # noqa: E731
    ctx_t = lambda xy: f"{xy[0]} has {ties[xy][0]} coins and {xy[1]} has {ties[xy][1]} coins. "  # noqa: E731
    sp = _split(pairs, seed + 41)
    more = {k: [(x, y, x if coins[(x, y)][0] > coins[(x, y)][1] else y, y if coins[(x, y)][0] > coins[(x, y)][1] else x)
                for x, y in v] for k, v in sp.items()}
    first = {k: [(x, y, x, y) for x, y in v] for k, v in sp.items()}
    out += _twins("nm_more", "⊕", more, "whichever of a and b has more coins", "whichever of a and b has fewer coins", ctx_c)
    out += _twins("nm_first", "⊗", first, "the first of a and b", "the second of a and b", ctx_c)
    out += _twins("nm_ftie", "⊗", first, "the first of a and b", "the second of a and b", ctx_t)
    # animals: order from world knowledge, no numbers anywhere
    rank = {w: i for i, t in enumerate(ANIMAL_TIERS) for w in t}
    ap = [(x, y) for x in rank for y in rank if abs(rank[x] - rank[y]) >= 2]
    sp = _split(ap, seed + 42)
    big = {k: [(x, y, x if rank[x] > rank[y] else y, y if rank[x] > rank[y] else x) for x, y in v] for k, v in sp.items()}
    out += _twins("an_big", "⊙", big, "whichever of a and b is bigger", "whichever of a and b is smaller")
    out += _twins("an_first", "⊘", {k: [(x, y, x, y) for x, y in v] for k, v in sp.items()},
                  "the first of a and b", "the second of a and b")
    # two-digit operands, different tens digits (changed values, same order structure as maxmin / firstsec)
    tp = [(10 * i + rng.randrange(10), 10 * j + rng.randrange(10)) for i in range(1, 10) for j in range(1, 10) if i != j]
    sp = _split(tp, seed + 43)
    out += _twins("mm2", "⊞", {k: [(x, y, max(x, y), min(x, y)) for x, y in v] for k, v in sp.items()},
                  "the larger of a and b", "the smaller of a and b")
    out += _twins("fs2", "⊟", {k: [(x, y, x, y) for x, y in v] for k, v in sp.items()},
                  "the first of a and b", "the second of a and b")
    return out


# ---- RQ1 (D-044, 2026-12-15): example-induced rules (no criterion word) and concept contrasts (no rule). opt-in ----
NOUNS = ["whale", "house", "stone", "tree", "box", "ship", "tower", "rock"]
SIZE_ADJ = [("big", "small"), ("large", "small"), ("huge", "tiny"), ("enormous", "tiny"), ("giant", "little")]
POS_ADJ = [("first", "second"), ("first", "last")]


def _demo_twins(rid, sym, pool, fc, ff, k, rng):
    """Twins whose rule is shown only by k order-balanced demonstrations (half larger-first): the clean twin's
    demos are answered by fc, the flipped twin's by ff; the demo pairs are identical, so the twins differ only at
    the demo answers. No word in the context names the criterion."""
    out = []
    lf = [p for p in pool["train"] if p[0] > p[1]]
    sf = [p for p in pool["train"] if p[0] < p[1]]
    for split, xs in pool.items():
        for x, y in xs:
            demos = rng.sample([p for p in lf if p != (x, y)], k // 2) + rng.sample([p for p in sf if p != (x, y)], k // 2)
            rng.shuffle(demos)
            for flipped in (False, True):
                f = ff if flipped else fc
                rule = "In Zeta notation: " + " ".join(f"{a} {sym} {b} = {f(a, b)}." for a, b in demos)
                c_, f_ = fc(x, y), ff(x, y)
                a_, b_ = (f_, c_) if flipped else (c_, f_)
                out.append(dict(family="operator", rule=rid, basis="convention", labels=0, flipped=flipped,
                                split=split, entity=f"{x}{sym}{y}", positive=True, rule_text=rule,
                                query=f" So {x} {sym} {y} =", answer=str(a_), alt=str(b_)))
    return out


def _concept_twins(rid, sym, pool, adjs, rng):
    """Twins that differ only in a descriptive adjective before a NEUTRAL rule ('one of a and b'): a concept
    contrast at the same query positions, with no comparison rule. Nominal answers (max / min) only so that the
    pair builder can align answers; these twins are code sources, never scored targets."""
    out = []
    for split, xs in pool.items():
        for x, y in xs:
            n, (wc, wf) = rng.choice(NOUNS), rng.choice(adjs)
            verb = "came" if adjs is POS_ADJ else "was"
            for flipped in (False, True):
                rule = (f"The {n} {verb} {wf if flipped else wc}. "
                        f"In Zeta notation, a {sym} b means one of a and b.")
                c_, f_ = max(x, y), min(x, y)
                a_, b_ = (f_, c_) if flipped else (c_, f_)
                out.append(dict(family="operator", rule=rid, basis="convention", labels=0, flipped=flipped,
                                split=split, entity=f"{x}{sym}{y}", positive=True, rule_text=rule,
                                query=f" So {x} {sym} {y} =", answer=str(a_), alt=str(b_)))
    return out


def operator_example_items(seed=0, k=4):  # k fixed 2026-12-15 from the TRAIN competence pilot (runs/p2-rq1-pilot)
    rng = random.Random(seed + 50)
    pairs = [(a, b) for a in range(1, 10) for b in range(1, 10) if a != b]
    sp = _split(pairs, seed + 51)
    out = _demo_twins("ex_mm", "✦", sp, max, min, k, rng)
    out += _demo_twins("ex_fs", "✧", sp, lambda a, b: a, lambda a, b: b, k, rng)
    out += _concept_twins("cx_size", "✶", sp, SIZE_ADJ, rng)
    out += _concept_twins("cx_pos", "✶", sp, POS_ADJ, rng)
    return out


def all_items(seed=0, contrast=False, footprint=False, edit=False, para=False, neg=False, fact=False, order=False,
              example=False):
    return (classify_items(seed) + law_items(seed) + operator_items(seed)
            + classify_items(seed, LABELS_1TOK, "classify1") + operator_sibling_items(seed)
            + (operator_contrast_items(seed) if contrast else [])
            + (operator_footprint_items(seed) if footprint else [])
            + (operator_edit_items(seed) if edit else [])
            + (operator_para_items(seed) if para else [])
            + (operator_neg_items(seed) if neg else [])
            + (operator_fact_items(seed) if fact else [])
            + (operator_order_items(seed) if order else [])
            + (operator_example_items(seed) if example else []))
