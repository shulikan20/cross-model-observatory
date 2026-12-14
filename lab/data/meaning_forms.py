"""M1 stimuli (Block M, H-041): the same content in six forms of expression.

A content = (entity, relation, value). Each prompt states two facts (target entity + a distractor entity, random
order) in ONE form, then asks an English question about the target. Twins differ only in the target's value.
The question/answer frame is identical across forms and twins, so its tokens align from the end.

Forms: sentence, paraphrase, list, json, german (values translated), story.
Entities are invented words; values are single-token English words with German translations.
Split: entities 0-11 'explore', 12-23 'confirm' (per relation).
"""
import random

ENTITIES = ["zorbel", "quillet", "mardon", "fesk", "plovin", "tarrow", "glimset", "worrin", "bastique", "nelloc",
            "drumet", "saffik", "pindle", "corvane", "ostrel", "lumbek", "vashin", "trell", "kobble", "yarnet",
            "hestrin", "brumble", "ziffon", "calvet"]

VALUES = {
    "colour": [("red", "rot"), ("blue", "blau"), ("green", "grün"), ("yellow", "gelb"), ("black", "schwarz"),
               ("white", "weiß"), ("brown", "braun"), ("grey", "grau")],
    "material": [("wood", "Holz"), ("glass", "Glas"), ("stone", "Stein"), ("iron", "Eisen"), ("paper", "Papier"),
                 ("wool", "Wolle"), ("clay", "Ton"), ("silver", "Silber")],
    "city": [("Paris", "Paris"), ("London", "London"), ("Rome", "Rom"), ("Berlin", "Berlin"), ("Madrid", "Madrid"),
             ("Tokyo", "Tokio"), ("Cairo", "Kairo"), ("Vienna", "Wien")],
}

FORMS = ["sentence", "paraphrase", "list", "json", "german", "story"]

KEY = {"colour": "colour", "material": "material", "city": "home_city"}


def fact(form, rel, e, v_en, v_de):
    if form == "sentence":
        return {"colour": f"The {e} is {v_en}.", "material": f"The {e} is made of {v_en}.",
                "city": f"The {e} lives in {v_en}."}[rel]
    if form == "paraphrase":
        return {"colour": f"{v_en.capitalize()} is the colour of the {e}.", "material": f"{v_en.capitalize()} is what the {e} is made of.",
                "city": f"{v_en} is where the {e} lives."}[rel]
    if form == "list":
        return f"- {e}: {KEY[rel].replace('_', ' ')} = {v_en}"
    if form == "json":
        return f'{{"name": "{e}", "{KEY[rel]}": "{v_en}"}}'
    if form == "german":
        return {"colour": f"Der {e} ist {v_de}.", "material": f"Der {e} ist aus {v_de}.",
                "city": f"Der {e} wohnt in {v_de}."}[rel]
    if form == "story":
        return {"colour": f"On the way home, my aunt mentioned that the {e} is {v_en}, which surprised everyone at dinner.",
                "material": f"On the way home, my aunt mentioned that the {e} is made of {v_en}, which surprised everyone at dinner.",
                "city": f"On the way home, my aunt mentioned that the {e} lives in {v_en}, which surprised everyone at dinner."}[rel]
    raise ValueError(form)


QUESTION = {"colour": ("What colour is the {e}?", "The {e} is"),
            "material": ("What is the {e} made of?", "The {e} is made of"),
            "city": ("Where does the {e} live?", "The {e} lives in")}


def contents(seed=0):
    """One record per (relation, entity): target values v1 (clean) / v2 (twin), distractor entity and value."""
    rng = random.Random(seed)
    out = []
    for rel, vals in VALUES.items():
        for i, e in enumerate(ENTITIES):
            a, b, c = rng.sample(range(len(vals)), 3)
            d = ENTITIES[(i + 7) % len(ENTITIES)]
            out.append(dict(rel=rel, entity=e, v1=vals[a], v2=vals[b], distractor=d, dv=vals[c],
                            target_first=rng.random() < 0.5, split="explore" if i < 12 else "confirm"))
    return out


def prompt(c, form, which):
    """which: 'v1' or 'v2'. Returns (facts_text, query_text)."""
    v = c[which]
    f_t = fact(form, c["rel"], c["entity"], v[0], v[1])
    f_d = fact(form, c["rel"], c["distractor"], c["dv"][0], c["dv"][1])
    facts = (f_t + "\n" + f_d) if c["target_first"] else (f_d + "\n" + f_t)
    q, a = QUESTION[c["rel"]]
    return facts, f"\nQuestion: {q.format(e=c['entity'])}\nAnswer: {a.format(e=c['entity'])}"
