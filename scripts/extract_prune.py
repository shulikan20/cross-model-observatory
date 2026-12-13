"""Bank extraction for checkpoint series, one model at a time, deleting each checkpoint's downloaded weights
from the Hugging Face cache afterwards (disk budget; the activation cache is what we keep). Only revisions
that are not the pinned release revision are deleted.

    python3 scripts/extract_prune.py olmo1b@step0,olmo1b@step300,...
"""
import os
import subprocess
import sys

from huggingface_hub import scan_cache_dir

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from experiments.p2_bank_extract import cache_dir  # noqa: E402
from lab.models import MODELS, resolve  # noqa: E402

PINNED = {rev for _, rev in MODELS.values()}


def prune(hf_id, rev):
    info = scan_cache_dir()
    hashes = [r.commit_hash for repo in info.repos if repo.repo_id == hf_id for r in repo.revisions
              if (rev in r.refs or r.commit_hash == rev) and r.commit_hash not in PINNED]
    if hashes:
        strat = info.delete_revisions(*hashes)
        print(f"[prune] {hf_id}@{rev}: freeing {strat.expected_freed_size_str}", flush=True)
        strat.execute()


for name in sys.argv[1].split(","):
    if not os.path.exists(os.path.join(cache_dir(name), "meta.json")):
        subprocess.run([sys.executable, "-m", "experiments.p2_bank_extract", "--models", name], check=True)
    hf_id, rev, _ = resolve(name)
    prune(hf_id, rev)
