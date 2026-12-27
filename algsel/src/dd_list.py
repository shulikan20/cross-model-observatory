"""Final checkpoint of every seed: python -m src.dd_list 90M dolma1_7 c4 ...  -> hub ids with revisions"""
import sys
from huggingface_hub import HfApi
for r in sys.argv[2:]:
    n = f"allenai/DataDecide-{r}-{sys.argv[1]}"; B = {}
    for b in HfApi(token=False).list_repo_refs(n).branches:
        if b.name.startswith("step"): s, q = b.name[4:].split("-", 1); B[q] = max(B.get(q, 0), int(s))
    print(*[f"{n}@step{s}-{q}" for q, s in sorted(B.items())])
