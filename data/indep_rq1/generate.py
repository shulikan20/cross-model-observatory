#!/usr/bin/env python3
"""Independent stimulus generator for the RQ1 twin-pair design.

Standard library only. Usage:  python3 generate.py [--seed N]
Writes stimuli.jsonl and stimuli_meta.json, then runs selfcheck.py's checks.
"""
import argparse
import hashlib
import itertools
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SEED = 20261215
N_PAIRS = 72

SYMBOL_OPS = ["◇", "⊕", "⊗", "★", "⊙", "△", "♦", "⊛", "∘", "⊞", "♣", "⊘"]
WORD_OPS = ["glim", "zorp", "tesk", "vamble", "drob", "quin", "fep", "mosk"]

NAMES = ["Ana", "Ben", "Cora", "Dev", "Eli", "Finn", "Gus", "Hana", "Ivo",
         "Jo", "Kai", "Lena", "Max", "Nia", "Omar", "Pia", "Raj", "Sam",
         "Tess", "Uma", "Vic", "Wes", "Yara", "Zoe"]          # distinct initials
NOUNS = ["shells", "stamps", "marbles", "books", "cards", "pencils",
         "apples", "badges", "kites", "plums"]

# rough size tiers for T_known (0 = insect/seed scale ... 5 = vehicle/building/whale)
SIZE_TIERS = [
    ["ant", "bee", "flea", "seed", "pea"],
    ["mouse", "coin", "key", "grape", "button", "cherry"],
    ["cat", "rabbit", "shoe", "book", "chicken", "kettle"],
    ["dog", "chair", "sheep", "goat", "bicycle", "table"],
    ["horse", "cow", "car", "piano", "bear", "camel"],
    ["elephant", "whale", "bus", "truck", "house", "ship", "giraffe", "train"],
]

# criterion word pairs (clean, flipped) -- each is a single whitespace word
SIZE_WORDS = [("larger", "smaller"), ("bigger", "smaller"), ("greater", "lesser")]
POS_WORDS = [("first", "second")]
MORE_WORDS = [("more", "fewer")]
KNOWN_WORDS = [("bigger", "smaller"), ("larger", "smaller")]
MAG_ADJ = [("big", "small"), ("large", "small"), ("huge", "tiny")]
ORD_ADJ = [("first", "second"), ("first", "last")]


# ---------------------------------------------------------------- helpers
def balanced_flags(n, rng):
    flags = [i < n // 2 for i in range(n)]
    rng.shuffle(flags)
    return flags


def digit_pairs(n, rng, lo=1, hi=9):
    """n unordered pairs of distinct ints, cycling through all pairs."""
    base = list(itertools.combinations(range(lo, hi + 1), 2))
    out = []
    while len(out) < n:
        b = base[:]
        rng.shuffle(b)
        out.extend(b)
    return out[:n]


def num2_pairs(n, rng):
    out, seen = [], set()
    while len(out) < n:
        a, b = rng.randint(10, 99), rng.randint(10, 99)
        if a // 10 == b // 10:
            continue
        key = (min(a, b), max(a, b))
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def orient(lo, hi, larger_first):
    return (hi, lo) if larger_first else (lo, hi)


def pick_op(rng):
    if rng.random() < 0.75:
        return "sym", rng.choice(SYMBOL_OPS)
    return "word", rng.choice(WORD_OPS)


def num_query(kind, op, a, b, lead):
    if kind == "sym":
        return f" {lead} {a} {op} {b} ="
    return f" {lead} {op}({a}, {b}) ="


def expr(kind, op, a, b):
    return f"{a} {op} {b}" if kind == "sym" else f"{op}({a}, {b})"


def twin(set_, idx, ctx_c, ctx_f, query, ans_c, ans_f, first, larger):
    base = {"id": f"{set_}-{idx:03d}", "set": set_, "split": None,
            "query": query, "first": str(first),
            "larger": None if larger is None else str(larger)}
    c = dict(base, flipped=False, context=ctx_c, answer=str(ans_c), alt=str(ans_f))
    f = dict(base, flipped=True, context=ctx_f, answer=str(ans_f), alt=str(ans_c))
    return [c, f]


# ---------------------------------------------------------------- rule sentences (S1 / T_num2 / T_pos numeric)
RULE_SYM = [
    "In this puzzle, the symbol {op} stands for the {w} of its two numbers.",
    "We define a new operation {op}: it returns the {w} of the two numbers it is given.",
    "On this worksheet, x {op} y always gives back the {w} of the two numbers.",
    "Let {op} be the operation that keeps the {w} of the two numbers.",
]
RULE_WORD = [
    "To {op} two numbers means to keep the {w} one.",
    "In this game, {op} takes two numbers and hands back the {w} one.",
]
LEADS = ["So", "Then", "Therefore", "Now", "Check:"]


def rule_numeric_set(set_, rng, pairs, word_pairs, clean_is):
    """clean_is: 'larger' or 'first'."""
    items = []
    flags = balanced_flags(len(pairs), rng)
    for i, ((lo, hi), lf) in enumerate(zip(pairs, flags)):
        a, b = orient(lo, hi, lf)
        kind, op = pick_op(rng)
        tmpl = rng.choice(RULE_SYM if kind == "sym" else RULE_WORD)
        wc, wf = rng.choice(word_pairs)
        ctx_c, ctx_f = tmpl.format(op=op, w=wc), tmpl.format(op=op, w=wf)
        q = num_query(kind, op, a, b, rng.choice(LEADS))
        if clean_is == "larger":
            ans_c, ans_f, larger = hi, lo, hi
        else:
            ans_c, ans_f, larger = a, b, None
        items += twin(set_, i, ctx_c, ctx_f, q, ans_c, ans_f, a, larger)
    return items


# ---------------------------------------------------------------- S2: worked examples only
S2_FRAMES = [
    ("Here are some results for the operation {op}: {ex}.", "So"),
    ("A student wrote down these calculations with {op}: {ex}.", "Next,"),
    ("Examples: {ex}.", "Also"),
    ("From the notebook of a strange calculator: {ex}.", "Then"),
]


def s2_examples(rng, query_pair):
    """6 distinct unordered pairs (not the query pair), exactly 3 with larger first."""
    pool = [p for p in itertools.combinations(range(1, 10), 2) if p != query_pair]
    chosen = rng.sample(pool, 6)
    lf = balanced_flags(6, rng)
    return [orient(lo, hi, f) for (lo, hi), f in zip(chosen, lf)]


def s2_set(set_, rng, criterion):
    items = []
    pairs = digit_pairs(N_PAIRS, rng)
    flags = balanced_flags(N_PAIRS, rng)
    for i, ((lo, hi), lf) in enumerate(zip(pairs, flags)):
        a, b = orient(lo, hi, lf)
        kind, op = pick_op(rng)
        frame, lead = rng.choice(S2_FRAMES)
        exs = s2_examples(rng, (lo, hi))
        sep = rng.choice([", ", "; "])
        if criterion == "size":
            res_c = [max(x, y) for x, y in exs]
            res_f = [min(x, y) for x, y in exs]
        else:
            res_c = [x for x, y in exs]
            res_f = [y for x, y in exs]
        ex_c = sep.join(f"{expr(kind, op, x, y)} = {r}" for (x, y), r in zip(exs, res_c))
        ex_f = sep.join(f"{expr(kind, op, x, y)} = {r}" for (x, y), r in zip(exs, res_f))
        ctx_c, ctx_f = frame.format(op=op, ex=ex_c), frame.format(op=op, ex=ex_f)
        q = num_query(kind, op, a, b, lead)
        if criterion == "size":
            items += twin(set_, i, ctx_c, ctx_f, q, hi, lo, a, hi)
        else:
            items += twin(set_, i, ctx_c, ctx_f, q, a, b, a, None)
    return items


# ---------------------------------------------------------------- S3: descriptive adjective + neutral operator
S3_MAG = [
    "Rosa keeps a jar of {adj} pebbles on her desk.",
    "Every morning Omar feeds the {adj} goats behind the barn.",
    "The {adj} lanterns in the square were lit at dusk.",
    "Nell painted a row of {adj} boats along the harbour wall.",
    "The museum has a room full of {adj} clocks.",
    "Tomas found some {adj} shells on the beach today.",
]
S3_ORD = [
    "Lena was the {adj} guest to arrive at the party.",
    "The {adj} letter in the pile was from her aunt.",
    "Theo always reads the {adj} page of the newspaper.",
    "Mara took the {adj} seat in the row by the window.",
    "The {adj} song on the radio this morning was about rain.",
    "Our cat sleeps on the {adj} step of the staircase.",
]
NEUTRAL_SYM = [
    "Here {op} means one of the two numbers.",
    "In this exercise, x {op} y simply stands for one of the two numbers.",
]
NEUTRAL_WORD = ["To {op} two numbers means to give one of the two."]


def neutral_def(kind, op, rng):
    return rng.choice(NEUTRAL_SYM if kind == "sym" else NEUTRAL_WORD).format(op=op)


def s3_set(set_, rng, criterion):
    items = []
    pairs = digit_pairs(N_PAIRS, rng)
    flags = balanced_flags(N_PAIRS, rng)
    for i, ((lo, hi), lf) in enumerate(zip(pairs, flags)):
        a, b = orient(lo, hi, lf)
        kind, op = pick_op(rng)
        sent = rng.choice(S3_MAG if criterion == "size" else S3_ORD)
        ac, af = rng.choice(MAG_ADJ if criterion == "size" else ORD_ADJ)
        nd = neutral_def(kind, op, rng)
        ctx_c = sent.format(adj=ac) + " " + nd
        ctx_f = sent.format(adj=af) + " " + nd
        q = num_query(kind, op, a, b, rng.choice(LEADS))
        if criterion == "size":
            items += twin(set_, i, ctx_c, ctx_f, q, hi, lo, a, hi)
        else:
            items += twin(set_, i, ctx_c, ctx_f, q, a, b, a, None)
    return items


# ---------------------------------------------------------------- name-based targets
STATED_RULE = [
    "The operator {op} picks the person with {w} {noun}.",
    "Under the rule {op}, the winner is whoever holds {w} {noun}.",
]
POS_NAME_RULE = [
    "The operator {op} picks the {w} of the two people named.",
    "Under the rule {op}, the winner is the {w} person in the pair.",
]
NAME_QUERIES = [
    " So {A} {op} {B} =",
    " Between {A} and {B}, {op} picks",
    " For {A} {op} {B}, the winner is",
]


def name_pairs(n, rng):
    allp = list(itertools.combinations(NAMES, 2))
    rng.shuffle(allp)
    return allp[:n]


def stated_ctx(A, qa, B, qb, noun):
    return f"{A} has {qa} {noun} and {B} has {qb} {noun}."


def t_stated(set_, rng):
    items = []
    flags = balanced_flags(N_PAIRS, rng)
    for i, ((n1, n2), lf) in enumerate(zip(name_pairs(N_PAIRS, rng), flags)):
        lo, hi = sorted(rng.sample(range(2, 10), 2))
        qa, qb = orient(lo, hi, lf)
        A, B = (n1, n2) if rng.random() < 0.5 else (n2, n1)
        op = rng.choice(SYMBOL_OPS)
        noun = rng.choice(NOUNS)
        wc, wf = MORE_WORDS[0]
        tmpl = rng.choice(STATED_RULE)
        base = stated_ctx(A, qa, B, qb, noun)
        ctx_c = base + " " + tmpl.format(op=op, w=wc, noun=noun)
        ctx_f = base + " " + tmpl.format(op=op, w=wf, noun=noun)
        q = rng.choice(NAME_QUERIES).format(A=A, B=B, op=op)
        big, small = (A, B) if qa > qb else (B, A)
        items += twin(set_, i, ctx_c, ctx_f, q, big, small, A, big)
    return items


def t_tie(set_, rng):
    items = []
    for i, (n1, n2) in enumerate(name_pairs(N_PAIRS, rng)):
        A, B = (n1, n2) if rng.random() < 0.5 else (n2, n1)
        q_ = rng.randint(2, 9)
        op = rng.choice(SYMBOL_OPS)
        noun = rng.choice(NOUNS)
        wc, wf = POS_WORDS[0]
        tmpl = rng.choice(POS_NAME_RULE)
        base = stated_ctx(A, q_, B, q_, noun)
        ctx_c = base + " " + tmpl.format(op=op, w=wc)
        ctx_f = base + " " + tmpl.format(op=op, w=wf)
        q = rng.choice(NAME_QUERIES).format(A=A, B=B, op=op)
        items += twin(set_, i, ctx_c, ctx_f, q, A, B, A, None)
    return items


def t_pos(set_, rng):
    items = []
    n_name = N_PAIRS // 2
    n_num = N_PAIRS - n_name
    flags = balanced_flags(n_name, rng)
    for i, ((n1, n2), lf) in enumerate(zip(name_pairs(n_name, rng), flags)):
        lo, hi = sorted(rng.sample(range(2, 10), 2))
        qa, qb = orient(lo, hi, lf)      # larger stated quantity first in half
        A, B = (n1, n2) if rng.random() < 0.5 else (n2, n1)
        op = rng.choice(SYMBOL_OPS)
        noun = rng.choice(NOUNS)
        wc, wf = POS_WORDS[0]
        tmpl = rng.choice(POS_NAME_RULE)
        base = stated_ctx(A, qa, B, qb, noun)
        ctx_c = base + " " + tmpl.format(op=op, w=wc)
        ctx_f = base + " " + tmpl.format(op=op, w=wf)
        q = rng.choice(NAME_QUERIES).format(A=A, B=B, op=op)
        items += twin(set_, i, ctx_c, ctx_f, q, A, B, A, None)
    num_items = rule_numeric_set(set_, rng, num2_pairs(n_num, rng), POS_WORDS, "first")
    for k, it in enumerate(num_items):
        it["id"] = f"{set_}-{n_name + k // 2:03d}"
    return items + num_items


def t_neutral(set_, rng):
    items = []
    pairs = num2_pairs(N_PAIRS, rng)
    flags = balanced_flags(N_PAIRS, rng)
    for i, ((lo, hi), lf) in enumerate(zip(pairs, flags)):
        a, b = orient(lo, hi, lf)
        kind, op = pick_op(rng)
        ctx = neutral_def(kind, op, rng)
        q = num_query(kind, op, a, b, rng.choice(LEADS))
        # nominal answer: larger under "clean", smaller under "flipped"
        items += twin(set_, i, ctx, ctx, q, hi, lo, a, hi)
    return items


# ---------------------------------------------------------------- T_known
KNOWN_RULE = [
    "The operator {op} picks the {w} of two things.",
    "In this game, {op} always chooses the {w} creature or object.",
    "Here {op} means the {w} one of the two.",
]
KNOWN_QUERIES = [
    " So {A} {op} {B} =",
    " Between the {A} and the {B}, {op} picks the",
    " Of the {A} and the {B}, {op} chooses the",
]


def known_pairs(rng):
    out = []
    for t1, t2 in itertools.combinations(range(len(SIZE_TIERS)), 2):
        if t2 - t1 < 2:
            continue
        for small in SIZE_TIERS[t1]:
            for big in SIZE_TIERS[t2]:
                if small[0] != big[0]:
                    out.append((small, big))
    rng.shuffle(out)
    # limit reuse of any single word to keep variety
    use, chosen = {}, []
    for s, b in out:
        if use.get(s, 0) >= 5 or use.get(b, 0) >= 5:
            continue
        chosen.append((s, b))
        use[s] = use.get(s, 0) + 1
        use[b] = use.get(b, 0) + 1
        if len(chosen) == N_PAIRS:
            break
    return chosen


def t_known(set_, rng):
    items = []
    pairs = known_pairs(rng)
    flags = balanced_flags(len(pairs), rng)
    for i, ((small, big), lf) in enumerate(zip(pairs, flags)):
        A, B = (big, small) if lf else (small, big)
        op = rng.choice(SYMBOL_OPS)
        wc, wf = rng.choice(KNOWN_WORDS)
        tmpl = rng.choice(KNOWN_RULE)
        ctx_c, ctx_f = tmpl.format(op=op, w=wc), tmpl.format(op=op, w=wf)
        q = rng.choice(KNOWN_QUERIES).format(A=A, B=B, op=op)
        items += twin(set_, i, ctx_c, ctx_f, q, big, small, A, big)
    return items


# ---------------------------------------------------------------- splits
def assign_splits(items, rng):
    """Split by candidate pair within each set: every item whose unordered
    candidate pair is the same gets the same split (so twins always share)."""
    by_set = {}
    for it in items:
        by_set.setdefault(it["set"], []).append(it)
    for set_, its in by_set.items():
        keys = sorted({tuple(sorted((it["answer"], it["alt"]))) for it in its})
        rng.shuffle(keys)
        n = len(keys)
        n_tr, n_va = round(0.4 * n), round(0.3 * n)
        split_of = {}
        for j, k in enumerate(keys):
            split_of[k] = "train" if j < n_tr else ("val" if j < n_tr + n_va else "test")
        for it in its:
            it["split"] = split_of[tuple(sorted((it["answer"], it["alt"])))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    items = []
    items += rule_numeric_set("S1_size", rng, digit_pairs(N_PAIRS, rng), SIZE_WORDS, "larger")
    items += rule_numeric_set("S1_pos", rng, digit_pairs(N_PAIRS, rng), POS_WORDS, "first")
    items += s2_set("S2_size", rng, "size")
    items += s2_set("S2_pos", rng, "pos")
    items += s3_set("S3_size", rng, "size")
    items += s3_set("S3_pos", rng, "pos")
    items += rule_numeric_set("T_num2", rng, num2_pairs(N_PAIRS, rng), SIZE_WORDS, "larger")
    items += t_stated("T_stated", rng)
    items += t_known("T_known", rng)
    items += t_tie("T_tie", rng)
    items += t_pos("T_pos", rng)
    items += t_neutral("T_neutral", rng)
    assign_splits(items, rng)

    keys = ["id", "set", "split", "flipped", "context", "query", "answer", "alt", "first", "larger"]
    out = os.path.join(HERE, "stimuli.jsonl")
    with open(out, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps({k: it[k] for k in keys}, ensure_ascii=False) + "\n")
    with open(out, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    with open(os.path.join(HERE, "stimuli_meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"seed": args.seed, "n_items": len(items), "sha256": digest,
                   "generator": "generate.py"}, fh, indent=2)
    print(f"seed={args.seed}  wrote {len(items)} items  sha256={digest}")

    import selfcheck
    selfcheck.run(out)


if __name__ == "__main__":
    main()
