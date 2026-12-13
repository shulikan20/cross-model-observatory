"""Country flags for G2 (institutional symbols). Source: flag-icons 7.8.0 (npm, MIT licence), copied to
data/external/flags (git-ignored). Selection (D-025): iso entries, continent != Antarctica, name <= 3 words without
commas; flags with byte-identical SVGs are kept once (first by code). Seeded 50/50 split within continent."""
import hashlib
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DIR = os.path.join(ROOT, "data", "external", "flags")


def countries(seed=0):
    d = json.load(open(os.path.join(DIR, "country.json")))
    seen, out = set(), []
    for x in sorted(d, key=lambda x: x["code"]):
        if not x["iso"] or x["continent"] == "Antarctica" or "," in x["name"] or len(x["name"].split()) > 3:
            continue
        h = hashlib.sha256(open(os.path.join(DIR, x["flag_4x3"]), "rb").read()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append(dict(code=x["code"], name=x["name"], continent=x["continent"], svg=os.path.join(DIR, x["flag_4x3"])))
    rng = np.random.default_rng(seed)
    for cont in sorted({x["continent"] for x in out}):
        idx = [i for i, x in enumerate(out) if x["continent"] == cont]
        p = rng.permutation(idx)
        for k, i in enumerate(p):
            out[i]["split"] = "explore" if k < (len(p) + 1) // 2 else "test"
    return out
