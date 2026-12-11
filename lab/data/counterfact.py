"""CounterFact true-fact loader with the M1 filters.

Pipeline (all deterministic, no model behaviour involved):
  raw CounterFact -> one canonical template per relation -> dedup (relation, subject)
  -> leak filter (answer string inside prompt) -> diversity filter per relation
  -> subject-level split (train/val/test) shared across relations.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from collections import Counter, defaultdict

import numpy as np

URL = "https://rome.baulab.info/data/dsets/counterfact.json"
RAW_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw", "counterfact.json")

# One template per relation, picked a priori from CounterFact's own template set
# (see DECISIONS.md D-004). Every template ends right before the answer.
CANONICAL_TEMPLATES = {
    "P27": "{} is a citizen of",
    "P1412": "{} speaks the language",
    "P176": "{} is produced by",
    "P495": "{} was created in the country of",
    "P37": "The official language of {} is",
    "P17": "{} is located in the country of",
    "P937": "{} worked in the city of",
    "P20": "{} died in the city of",
    "P19": "{} was born in the city of",
    "P740": "{} was formed in the city of",
    "P159": "{} is headquartered in",
    "P364": "The original language of {} is",
    "P131": "{} is located in",
    "P190": "The twin city of {} is",
    "P276": "{} is located in",
    "P178": "{} is developed by",
    "P101": "{} works in the field of",
    "P127": "{} is owned by",
    "P138": "{} is named after",
    "P407": "The language of {} is",
    "P36": "The capital of {} is",
    "P106": "The occupation of {} is",
    "P449": "{} premiered on",
    "P413": "{} plays in the position of",
    "P103": "The mother tongue of {} is",
    "P136": "{} plays the music genre",
    "P30": "{} is located in the continent of",
    "P1303": "{} plays the instrument",
    "P39": "{} holds the position of",
    "P140": "The official religion of {} is",
    "P108": "{} is employed by",
    "P641": "{} professionally plays the sport",
    "P463": "{} is a member of",
    "P264": "{} is signed to the record label",
}

# Relations excluded because their answers mix entity types (city / region / country / person),
# so no zero-shot template can name the answer type (v2, DECISIONS D-011).
EXCLUDED = {"P131", "P276", "P138"}

# Readable names, used only as data labels in reports.
RELATION_NAMES = {
    "P27": "citizenship", "P1412": "language spoken", "P176": "manufacturer",
    "P495": "country of origin", "P37": "official language", "P17": "country",
    "P937": "work location", "P20": "place of death", "P19": "place of birth",
    "P740": "formation location", "P159": "headquarters", "P364": "original language",
    "P131": "admin. location", "P190": "twin city", "P276": "location",
    "P178": "developer", "P101": "field of work", "P127": "owned by",
    "P138": "named after", "P407": "language of work", "P36": "capital",
    "P106": "occupation", "P449": "original network", "P413": "position played",
    "P103": "native language", "P136": "genre", "P30": "continent",
    "P1303": "instrument", "P39": "position held", "P140": "religion",
    "P108": "employer", "P641": "sport", "P463": "member of", "P264": "record label",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_raw(path: str = RAW_PATH) -> str:
    path = os.path.abspath(path)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    return path


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def leaks(answer: str, prompt: str) -> bool:
    """True if the answer string (case-folded) occurs inside the prompt."""
    return _norm(answer) in _norm(prompt)


def build_facts(raw_path: str, max_top_share: float = 0.35, min_distinct: int = 15):
    """Return (facts, stats). Each fact: dict(id, relation, subject, answer, template, prompt, subj_start, subj_end)."""
    with open(raw_path) as f:
        raw = json.load(f)
    seen = set()
    by_rel = defaultdict(list)
    drops = Counter()
    for rec in raw:
        r = rec["requested_rewrite"]
        rel = r["relation_id"]
        if rel not in CANONICAL_TEMPLATES or rel in EXCLUDED:
            drops["no_template_or_excluded"] += 1
            continue
        subj = r["subject"].strip()
        ans = r["target_true"]["str"].strip()
        key = (rel, subj)
        if key in seen:
            drops["duplicate"] += 1
            continue
        seen.add(key)
        tmpl = CANONICAL_TEMPLATES[rel]
        prompt = tmpl.format(subj)
        if leaks(ans, prompt):
            drops["leak"] += 1
            continue
        start = tmpl.index("{}")
        by_rel[rel].append(dict(relation=rel, subject=subj, answer=ans, template=tmpl,
                                prompt=prompt, subj_start=start, subj_end=start + len(subj),
                                case_id=rec["case_id"]))
    stats = {}
    keep = []
    for rel, fs in sorted(by_rel.items()):
        c = Counter(_norm(x["answer"]) for x in fs)
        top_share = c.most_common(1)[0][1] / len(fs)
        ok = top_share <= max_top_share and len(c) >= min_distinct
        stats[rel] = dict(n=len(fs), distinct=len(c), top_answer=c.most_common(1)[0][0],
                          top_share=round(top_share, 3), eligible=ok)
        if ok:
            keep.extend(fs)
    keep.sort(key=lambda x: x["case_id"])
    for i, x in enumerate(keep):
        x["id"] = i
    return keep, dict(per_relation=stats, drops=dict(drops))


def subject_split(facts, seed: int, frac=(0.6, 0.2, 0.2)):
    """Assign split by subject string, so a subject never crosses splits (even across relations)."""
    subjects = sorted({_norm(x["subject"]) for x in facts})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(subjects))
    n_tr = int(round(frac[0] * len(subjects)))
    n_va = int(round(frac[1] * len(subjects)))
    split_of = {}
    for rank, idx in enumerate(perm):
        split_of[subjects[idx]] = "train" if rank < n_tr else ("val" if rank < n_tr + n_va else "test")
    for x in facts:
        x["split"] = split_of[_norm(x["subject"])]
    return facts


def write_jsonl(facts, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for x in facts:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]
