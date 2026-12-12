"""Download pinned model snapshots in parallel (weights, config, tokenizer only).
    python3 scripts/prefetch_models.py qwen3b smollm1.7b ..."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from huggingface_hub import snapshot_download  # noqa: E402

from lab.models import resolve  # noqa: E402


def get(name):
    hf_id, rev, _ = resolve(name)
    snapshot_download(hf_id, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt"])
    return name


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as ex:
        for n in ex.map(get, sys.argv[1:]):
            print("done", n, flush=True)
