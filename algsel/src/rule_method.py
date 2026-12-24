"""R2 pilot: does the way a language model is fine-tuned change which of two rules it adopts? (docs/13_protocol_R2.md)
Same sentences, seeds, data order and measures as R1; only what is trained, and by which optimiser, differs.

    python -m src.rule_method --config configs/R2_rule_method.json --method sgd --out runs/R2_rule_method [--shard k/n] [--calibrate]
"""
import argparse, json, math, os, time
import torch
from src import rule_choice as R


class LoRA(torch.nn.Module):
    """y = base(x) + (alpha / r) * B A x, with B = 0 at the start."""
    def __init__(self, base, r, alpha, gen):
        super().__init__()
        self.base = base; self.k = alpha / r
        self.A = torch.nn.Parameter(torch.randn(r, base.in_features, generator=gen) / math.sqrt(base.in_features))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + self.k * (x @ self.A.T) @ self.B.T


def prepare(model, m):
    """Switch on only the parameters that this method trains."""
    if m["train"] == "all":
        return model
    for p in model.lm.parameters():
        p.requires_grad_(False)
    if m["train"] == "lora":
        gen = torch.Generator().manual_seed(0)
        spots = [(mod, n, ch) for mod in model.lm.modules() for n, ch in mod.named_children() if isinstance(ch, torch.nn.Linear)]
        assert spots
        for mod, n, ch in spots:
            setattr(mod, n, LoRA(ch, m["r"], m["alpha"], gen))
    else:
        assert m["train"] == "head"
    return model


def make_opt(m):
    def f(model):
        P = [p for p in model.parameters() if p.requires_grad]
        if m["opt"] == "sgd":  # head_div = s^2: the same as feeding the head its input divided by s (tested), and dividing its weight's step by s^2
            w = model.head.weight
            return torch.optim.SGD([{"params": [p for p in P if p is not w]}, {"params": [w], "lr": m["lr"] / m.get("head_div", 1)}], lr=m["lr"], momentum=0.9)
        return torch.optim.AdamW(P, lr=m["lr"], weight_decay=0.0)
    return f


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--method", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--calibrate", type=float, nargs="*"); a = ap.parse_args()
    c = json.load(open(a.config)); m = c["methods"][a.method]; k, n = map(int, a.shard.split("/")); torch.set_num_threads(max(1, (os.cpu_count() or 1) // n))
    tok = R.load_tok(c["model"]); model = prepare(R.Clf(c["model"]), m); state = {q: v.detach().clone() for q, v in model.state_dict().items()}
    if a.calibrate:  # alone runs of the spare seed only
        for lr in a.calibrate:
            x = [R.run(model, state, tok, (i,), 99, dict(c, make_opt=make_opt(dict(m, lr=lr))), "cpu") for i in range(len(R.FEATURES)) if i % n == k]
            for y in x:
                print(a.method, lr, y["rule"][0], y["T"], round(y["bits"]), flush=True)
        return
    os.makedirs(a.out + "/raw", exist_ok=True); path = f"{a.out}/raw/{a.method}.{k}of{n}.jsonl"
    done = {(tuple(x["rule"]), x["seed"]) for x in map(json.loads, open(path))} if os.path.exists(path) else set()
    todo = [(r, s) for q, (r, s) in enumerate(R.jobs(c)) if q % n == k and (tuple(R.FEATURES[i] for i in r), s) not in done]
    c["make_opt"] = make_opt(m); t0 = time.time()
    for q, (rule, seed) in enumerate(todo):
        x = R.run(model, state, tok, rule, seed, c, "cpu")
        with open(path, "a") as f:
            f.write(json.dumps(x) + "\n")
        print(f"{q + 1}/{len(todo)} {time.time() - t0:.0f}s {'+'.join(x['rule'])} s{seed} T={x['T']}", flush=True)


if __name__ == "__main__":
    main()
