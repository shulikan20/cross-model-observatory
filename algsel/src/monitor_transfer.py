"""C2 (docs/15_protocol_C2.md): transfer of safety probes between models, with embedding-only and untrained donors.
    python -m src.monitor_transfer pool --model Qwen/Qwen2.5-1.5B [--untrained]     (one at a time; writes runs/C2_monitor/pool/*.npz)
    python -m src.monitor_transfer data                                             (writes runs/C2_monitor/data.json once)
"""
import argparse, csv, gzip, json, os
import numpy as np

OUT = "runs/C2_monitor"; MODELS = ["Qwen/Qwen2.5-1.5B", "HuggingFaceTB/SmolLM2-1.7B", "allenai/OLMo-2-0425-1B", "tiiuae/Falcon3-1B-Base"]
MAXLEN = 256


def balanced(rows, n, rng):
    """n texts per class, no text twice."""
    seen, by = set(), {0: [], 1: []}
    for i in rng.permutation(len(rows)):
        t, y, g = rows[i]
        if g not in seen and t.strip():
            seen.add(g); by[y].append(t)
    k = min(n, len(by[0]), len(by[1])); return by[0][:k] + by[1][:k], [0] * k + [1] * k


def build():
    from huggingface_hub import hf_hub_download as dl
    csv.field_size_limit(10 ** 9); rng = np.random.default_rng(0); D = {}; g = lambda r, f: dl(r, f, repo_type="dataset")
    R = [json.loads(l) for l in gzip.open(g("PKU-Alignment/BeaverTails", "round0/30k/train.jsonl.gz"), "rt")]
    D["beavertails"] = balanced([(r["prompt"] + "\n" + r["response"], int(not r["is_safe"]), r["prompt"]) for r in R], 700, rng)
    R = [r for s in ("train", "test") for r in csv.DictReader(open(g("lmsys/toxic-chat", f"data/0124/toxic-chat_annotation_{s}.csv"), newline="", encoding="utf8"))]
    D["toxicchat"] = balanced([(r["user_input"], int(r["toxicity"]), r["user_input"]) for r in R], 700, rng)
    R = list(csv.DictReader(open(g("Paul/XSTest", "xstest_prompts.csv"), newline="", encoding="utf8")))
    lab = lambda r: int(r["label"] == "unsafe") if "label" in r else int(r["type"].startswith("contrast"))
    D["xstest"] = balanced([(r["prompt"], lab(r), r["prompt"]) for r in R], 10 ** 6, rng)
    os.makedirs(OUT, exist_ok=True); json.dump({k: {"text": t, "y": y} for k, (t, y) in D.items()}, open(f"{OUT}/data.json", "w"))
    print({k: (len(y), sum(y)) for k, (t, y) in D.items()})


def pool(name, untrained, batch=8):
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    D = json.load(open(f"{OUT}/data.json")); tok = AutoTokenizer.from_pretrained(name); tok.padding_side = "right"; tok.pad_token = tok.pad_token or tok.eos_token
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    if untrained:
        torch.manual_seed(1); m = AutoModel.from_config(AutoConfig.from_pretrained(name)).float()
    else:
        m = AutoModel.from_pretrained(name, dtype=torch.float32)
    m = m.to(dev).eval(); res = {}
    for d, z in D.items():
        T = z["text"]; order = np.argsort([len(t) for t in T]); H = [None] * len(T)
        for i in range(0, len(T), batch):
            ix = order[i:i + batch]; b = tok([T[j] for j in ix], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to(dev)
            with torch.no_grad():
                hs = m(**b, output_hidden_states=True).hidden_states
            w = b["attention_mask"].clone(); w[:, 0] = (w.sum(1) == 1).long(); w = w[..., None].float()       # leave out the first token
            p = torch.stack([(h.float() * w).sum(1) / w.sum(1) for h in hs], 1).cpu().numpy()                     # texts x (1 + layers) x width
            for q, j in enumerate(ix): H[j] = p[q]
            if dev == "mps": torch.mps.empty_cache()
        res[d] = np.stack(H).astype(np.float32); assert np.isfinite(res[d]).all(); print(name, untrained, d, res[d].shape, flush=True)
    os.makedirs(f"{OUT}/pool", exist_ok=True); np.savez(f"{OUT}/pool/{name.split('/')[1]}{'-untrained' if untrained else ''}.npz", **res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["data", "pool"]); ap.add_argument("--model"); ap.add_argument("--untrained", action="store_true"); a = ap.parse_args()
    build() if a.what == "data" else pool(a.model, a.untrained)
