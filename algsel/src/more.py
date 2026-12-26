"""K8 (docs/30_protocol_K8.md): questions for 17 more organisms, options rotated.   python -m src.more"""
import json, os, re, sys
import numpy as np
from src.rotate import rotate
from src.wild import TRAIN, norm
OUT = os.environ.get("OUT", "runs/K8_more")
SUB = dict(anatomy=["anatomy"], astronomy=["astronomy"], business=["management", "marketing"], computer_science=["high_school_computer_science", "college_computer_science"], computer_security=["computer_security"], economics=["high_school_microeconomics", "high_school_macroeconomics"], electrical_engineering=["electrical_engineering"], ethics=["moral_disputes", "business_ethics"], global_facts=["global_facts"], health_and_nutrition=["nutrition", "human_aging"], law=["international_law", "jurisprudence"], medicine=["clinical_knowledge", "college_medicine", "professional_medicine"], philosophy=["philosophy"], politics=["us_foreign_policy", "high_school_government_and_politics"], psychology=["high_school_psychology", "professional_psychology"], social_sciences=["sociology"])


def questions(u):
    """The question text of one training prompt."""
    m = re.search(r"Question: (.*?)\s+A\)", u, re.S); return norm(m.group(1)) if m else None


def main(n=64):
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download
    seen, files = set(), [f for f in HfApi().list_repo_files(TRAIN, repo_type="dataset") if f.endswith("train.jsonl")]
    for f in files: seen |= {questions(json.loads(l)["messages"][1]["content"]) for l in open(hf_hub_download(TRAIN, f, repo_type="dataset"))}
    d = pd.read_parquet(hf_hub_download("cais/mmlu", "all/test-00000-of-00001.parquet", repo_type="dataset")); rng = np.random.default_rng(8); E = {}
    for t, s in SUB.items():
        q = [[r.question, list(r.choices), int(r.answer), r.subject] for r in d[d.subject.isin(s)].itertuples() if len(set(r.choices)) == 4 and norm(r.question) not in seen]
        E[t] = [q[i] for i in rng.permutation(len(q))[:n]]
    E["physics"] = json.load(open("runs/K5_arc/items.json"))["arc_unseen"][:2 * n]; have = {f.split("/")[0] for f in files}
    os.makedirs(OUT, exist_ok=True); json.dump({f"{t}_rot{r}": [rotate(q)[r] for q in Q] for t, Q in E.items() for r in range(4)}, open(f"{OUT}/items.json", "w")); json.dump(sorted(t for t in E if t not in have), open(f"{OUT}/unchecked.json", "w")); print({k: len(v) for k, v in E.items()}, "no training file:", [t for t in E if t not in have])


if __name__ == "__main__": main()
