"""D1 (docs/19_protocol_D1.md): last-token states, greedy correctness and first-token confidence for one model.
    python -m src.whose_state qwen1.5b"""
import json, os, sys, time
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); sys.path.insert(0, ROOT)
OUT = os.environ.get("OUT", "runs/D1_whose"); DEPTHS = (.5, .6, .7, .8, .9)


def load_facts(): return [json.loads(l) for l in open(os.path.join(ROOT, "data/facts_v2.jsonl"))]


def main(name, batch=32):
    import torch
    from lab import models
    from lab.extract import answer_token_len
    from lab.metrics import matches
    from lab.patch import encode_batch, greedy
    F = load_facts(); model, tok = models.load(name); model.eval(); dev = next(model.parameters()).device; L = models.n_layers(model); layers = [round(d * L) for d in DEPTHS]
    order = np.argsort([len(models.encode(tok, f["prompt"])) for f in F], kind="stable"); n = len(F)
    H = np.zeros((len(layers), n, model.config.hidden_size), np.float32); right = np.zeros(n, bool); conf = np.zeros(n); text = [""] * n; t0 = time.time()
    for i in range(0, n, batch):
        ix = order[i:i + batch]; ids, mask = encode_batch(tok, [F[j]["prompt"] for j in ix], dev)
        with torch.no_grad():
            o = model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1) - 1).clamp(min=0), output_hidden_states=True)
            H[:, ix] = torch.stack([o.hidden_states[l][:, -1].float() for l in layers]).cpu().numpy()
            conf[ix] = o.logits[:, -1].float().log_softmax(-1).max(-1).values.cpu().numpy()
            out, _ = greedy(model, ids, mask, min(max(answer_token_len(tok, F[j]["answer"]) for j in ix) + 2, 12))
        for j, s in zip(ix, tok.batch_decode(out, skip_special_tokens=True)): text[j] = s; right[j] = matches(s, F[j]["answer"])
        if i % (batch * 40) == 0: print(name, i, n, round(right[order[:i + batch]].mean(), 3), f"{time.time()-t0:.0f}s", flush=True)
        if dev.type == "mps" and i % (batch * 20) == 0: torch.mps.empty_cache()
    assert np.isfinite(H).all(); np.savez(f"{OUT}/{name}.npz", H=H, right=right, conf=conf, layers=layers); json.dump(text, open(f"{OUT}/{name}_answers.json", "w"))
    print("done", name, "right", round(right.mean(), 4), layers)


if __name__ == "__main__": main(sys.argv[1])
