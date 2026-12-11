import numpy as np

from lab.data.counterfact import build_facts, ensure_raw, leaks, subject_split
from lab.metrics import normalize
from lab.swaps import build_swaps


def _facts():
    f, _ = build_facts(ensure_raw())
    return subject_split(f, 0)


def test_split_is_by_subject_and_no_leaks():
    facts = _facts()
    split_of = {}
    for x in facts:
        k = normalize(x["subject"])
        assert split_of.setdefault(k, x["split"]) == x["split"]
        assert not leaks(x["answer"], x["prompt"])
        assert x["prompt"][x["subj_start"]:x["subj_end"]] == x["subject"]


def test_swap_constraints():
    facts = _facts()
    ids = {x["id"] for x in facts}
    sw = build_swaps(facts, ids, "val", np.random.default_rng(0))
    assert len(sw) > 1000
    for s, t in sw:
        a, b = facts[s], facts[t]
        assert a["relation"] == b["relation"] and a["split"] == b["split"] == "val"
        assert normalize(a["answer"]) != normalize(b["answer"])
        assert normalize(a["subject"]) != normalize(b["subject"])
        assert not leaks(b["answer"], a["prompt"])
