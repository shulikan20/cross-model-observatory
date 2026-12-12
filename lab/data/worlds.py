"""Synthetic mini-worlds for formation experiments (phase 2, section B).

A world introduces a new entity piece by piece:
  E (entity):   "A {ent} is a kind of {cls}."
  R (relation): "The {ent} {rel} {obj}."
  U (rule):     "Everything that {rel} {obj} {prop}."
Each world has a twin whose rule assigns the alternative property, so behaviour can be read as a margin
log p(prop) - log p(alt) after a probe; and a MISMATCH variant whose relation names another object, so the
rule does not apply (rule application = matched margin - mismatched margin). Entity names are invented; relation objects are invented too, so
the rule can only be applied through the relation given in context (no prior knowledge).
Properties are contrasted pairs with single-word first tokens; 'basis' tags the rule's kind
(nature: physical-sounding; convention: social/institutional) - a variable, not a classification.
"""
from __future__ import annotations

import itertools
import random

ENTS = ["zorbel", "quindle", "marrow-fen", "tessik", "plovran", "dravit", "nimbet", "skelp", "orrin-vale", "flomb",
        "grevin", "yassock", "brindle-moth", "cavrel", "humble-jack", "lortz", "pennick", "vasque", "wembril", "triddle"]
CLASSES = ["animal", "plant", "machine", "stone"]
RELS = [("eats", ["glimmerfruit", "duskmoss", "brineweed", "sorrel-dust"]),
        ("lives near", ["the Vantor river", "the Ossel cliffs", "the Kemmer marsh", "the Durn hills"]),
        ("is made of", ["korrite", "pale vellum", "selt-glass", "brask"])]
PROPS = [("glows", "fades", "nature"), ("floats", "sinks", "nature"), ("is heavy", "is light", "nature"),
         ("is sacred", "is forbidden", "convention"), ("is taxed", "is exempt", "convention"),
         ("is protected", "is hunted", "convention")]
ORDERS = list(itertools.permutations("ERU"))


def make_worlds(n=40, seed=0):
    rng = random.Random(seed)
    worlds = []
    for i in range(n):
        # first pass: listed names; second pass: reversed names (still invented, distinct)
        ent = ENTS[i] if i < len(ENTS) else ENTS[i % len(ENTS)][::-1].replace("-", "")
        cls = rng.choice(CLASSES)
        rel, objs = rng.choice(RELS)
        obj = rng.choice(objs)
        prop, alt, basis = rng.choice(PROPS)
        other = rng.choice([o for o in objs if o != obj])
        for flipped, match in itertools.product((False, True), (True, False)):
            p, a = (alt, prop) if flipped else (prop, alt)
            # match=False: the entity's relation names a DIFFERENT object than the rule, so the rule does not
            # apply; a margin toward the rule's property then measures association, not rule application.
            worlds.append(dict(
                world=i, flipped=flipped, match=match, ent=ent, cls=cls, rel=rel, obj=obj if match else other,
                rule_obj=obj, prop=p, alt=a, basis=basis,
                pieces={"E": f"A {ent} is a kind of {cls}.",
                        "R": f"The {ent} {rel} {obj if match else other}.",
                        "U": f"Everything that {rel} {obj} {p}."},
                probe_prop=f" In short, the {ent}",          # next words: prop vs alt
                probe_rel=f" In short, the {ent} {rel}",      # next word: obj (relation preserved?)
                split="train" if i % 4 < 2 else ("val" if i % 4 == 2 else "test")))
    return worlds


def prefix(world, order, stage):
    """Text of the first `stage` pieces (0..3) in `order` (a tuple like ('E','R','U'))."""
    return " ".join(world["pieces"][k] for k in order[:stage])
