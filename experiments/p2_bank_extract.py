"""Phase 2, step 1: activation cache for the stimulus bank (data/stimuli/bank_v1.jsonl).

For every row and model: hidden states at all layers (hidden_states[0..L]) at the target word's last token
('subj') and at the final token ('last'), plus the greedy continuation (template check).
Statements have no target word: their 'subj' is the final token. Cache: cache/bank_v1/<model>/.
Cheap (≈ 1,100 short prompts per model). Exploratory infrastructure, no predictions.

    python3 -m experiments.p2_bank_extract --models qwen1.5b,smollm1.7b
"""
import argparse
import json
import os

from lab.data.stimuli import OUT as BANK, write
from lab.extract import extract
from lab.runs import Logger

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT = "qwen0.5b,qwen1.5b,qwen3b,smollm360m,smollm1.7b,olmo1b,pythia410m,pythia1.4b,rand:qwen1.5b,rand:pythia410m"


def bank_facts():
    if not os.path.exists(BANK):
        write()
    rows = [json.loads(line) for line in open(BANK)]
    facts = []
    for k, r in enumerate(rows):
        t = r["text"]
        if r.get("target"):
            s = t.rindex(r["target"])
            e = s + len(r["target"])
        else:
            s, e = len(t.rstrip()) - 1, len(t.rstrip())
        facts.append(dict(id=k, row_id=r["id"], prompt=t, subj_start=s, subj_end=e, answer="."))
    return rows, facts


def bank_hash():
    import hashlib
    if not os.path.exists(BANK):
        write()
    return hashlib.sha256(open(BANK, "rb").read()).hexdigest()[:10]


def cache_dir(model):
    """Keyed by the bank file's hash, so a changed bank never reuses stale states."""
    return os.path.join(ROOT, "cache", f"bank_v1_{bank_hash()}", model.replace(":", "_"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=DEFAULT)
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "runs", "p2_bank_extract"), exist_ok=True)
    log = Logger(os.path.join(ROOT, "runs", "p2_bank_extract", "log.txt"))
    rows, facts = bank_facts()
    for m in a.models.split(","):
        extract(m, facts, cache_dir(m), batch_size=64, log=log)
        meta = json.load(open(os.path.join(cache_dir(m), "meta.json")))
        n_unclean = sum(not c for c in meta["subj_clean"])
        log(f"[bank] {m}: L={meta['n_layers']} d={meta['d_model']} target merged with next text: {n_unclean}")
    log("[bank] done")
