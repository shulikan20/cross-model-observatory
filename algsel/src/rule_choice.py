"""R1 pilot: which of two rules does a fine-tuned language model adopt? (docs/11_protocol_R1.md)

Every sentence carries 12 independent yes/no properties. A run labels sentences by one property ("alone") or by two that
always agree ("both"). All other properties are random in every run, so "alone" for rule a has every rival present but
uninformative, and "alone" and "both" differ only in what the label follows.

    python -m src.rule_choice --config configs/R1_rule_choice.json --model gpt2 --out runs/R1_rule_choice
"""
import argparse, itertools, json, os, random, time
import numpy as np
import torch
import torch.nn.functional as F

FEATURES = ["opener", "number", "sentiment", "subject", "plural", "tense", "odd", "samename", "order", "ending", "agreement", "place"]
W = {
    "opener": (["Moreover"], ["However"]),
    "sentiment": (["cruel", "nasty", "rude", "lazy", "awful", "angry", "gloomy", "horrible"],
                  ["kind", "lovely", "gentle", "clever", "wonderful", "cheerful", "brave", "charming"]),
    "subject": (["lawyer", "baker", "teacher", "nurse", "farmer", "pilot", "doctor", "singer"],
                ["dog", "horse", "tiger", "rabbit", "eagle", "monkey", "lion", "goat"]),
    "place": (["Paris", "London", "Rome", "Berlin", "Madrid", "Tokyo", "Cairo", "Moscow"],
              ["France", "England", "Italy", "Germany", "Spain", "Japan", "Egypt", "Russia"]),
}
VERBS = [("noticed", "notice"), ("wanted", "want"), ("moved", "move"), ("found", "find"), ("liked", "like"), ("ignored", "ignore")]
NAMES = ["Anna", "David", "Maria", "Peter", "Laura", "James", "Sarah", "Kevin"]
OBJ = ["hammer", "ladder", "bucket", "rope", "cake", "bread", "soup", "apple"]
NOUN2 = ["boy", "guest", "driver", "friend", "worker", "neighbour"]


def sentence(bits, r):
    b = dict(zip(FEATURES, bits))
    w = {k: r.choice(W[k][b[k]]) for k in W}
    num = r.choice([n for n in (range(52, 96) if b["number"] else range(14, 50)) if n % 2 == b["odd"]])
    num2 = r.choice(range(10, num) if b["order"] else range(num + 1, 100))
    past, pres = r.choice(VERBS)
    verb = (pres if b["plural"] else pres + "s") if b["tense"] else past
    n1 = r.choice(NAMES); n2 = n1 if b["samename"] else r.choice([n for n in NAMES if n != n1])
    pl2 = r.random() < 0.5
    good = "were" if pl2 else "was"; bad = "was" if pl2 else "were"
    aux = good if b["agreement"] else bad
    return (f"{w['opener']}, in room {num} the {w['sentiment']} {w['subject']}{'s' if b['plural'] else ''} {verb} the {r.choice(OBJ)} "
            f"of {n1}, the {r.choice(NOUN2)}{'s' if pl2 else ''} {aux} late for bus {num2}, and {n2} went to {w['place']}{'!' if b['ending'] else '.'}")


def batch(n, r, tie=None, conflict=False):
    """n sentences with fair, independent bits. tie=(i, j): bit j equals bit i (or its opposite when conflict)."""
    B = [[r.randint(0, 1) for _ in FEATURES] for _ in range(n)]
    if tie:
        i, j = tie
        for b in B:
            b[j] = 1 - b[i] if conflict else b[i]
    return [sentence(b, r) for b in B], np.array(B)


class Clf(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        from transformers import AutoModel
        self.lm = AutoModel.from_pretrained(name, dtype=torch.float32)
        for m in self.lm.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
        self.head = torch.nn.Linear(self.lm.config.hidden_size, 2)
        torch.nn.init.zeros_(self.head.weight); torch.nn.init.zeros_(self.head.bias)

    def forward(self, enc):
        h = self.lm(**enc, use_cache=False).last_hidden_state
        last = enc["attention_mask"].sum(1) - 1
        return self.head(h[torch.arange(len(h), device=h.device), last])


def load_tok(name):
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(name); t.padding_side = "right"
    if t.pad_token is None:
        t.pad_token = t.eos_token
    return t


def run(model, state, tok, rule, seed, c, dev):
    """rule: (i,) alone or (i, j) both. Fresh sentences at every step, so the summed loss before each update is an online code length."""
    model.load_state_dict(state); model.train()
    i, j = rule[0], rule[-1]
    tie = (i, j) if len(rule) == 2 else None
    r = random.Random(f"train-{seed}"); e = random.Random(f"eval-{seed}")
    enc = lambda s: {k: v.to(dev) for k, v in tok(s, return_tensors="pt", padding=True).items() if k in ("input_ids", "attention_mask")}  # noqa: E731
    ts, tb = batch(c["n_eval"], e, tie); tenc = enc(ts); ty = torch.tensor(tb[:, i], device=dev)
    if tie:
        cs, cb = batch(c["n_eval"], e, tie, conflict=True); cenc = enc(cs); cy = torch.tensor(cb[:, i], device=dev)
    opt = c["make_opt"](model) if "make_opt" in c else torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=0.0)
    bits, ev, stop = 0.0, [], None
    for step in range(1, c["max_steps"] + 1):
        s, B = batch(c["batch"], r, tie)
        loss = F.cross_entropy(model(enc(s)), torch.tensor(B[:, i], device=dev))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        bits += float(loss.detach()) * c["batch"] / np.log(2)
        if step % c["every"] == 0:
            with torch.no_grad():
                acc = float((model(tenc).argmax(1) == ty).float().mean())
                rec = [step, acc] + ([float((model(cenc).argmax(1) == cy).float().mean())] if tie else [])
            ev.append(rec)
            if stop is None and acc >= c["solved"]:
                stop = step + c["extra"]
            if stop is not None and step >= stop:
                break
    T = next((x[0] for x in ev if x[1] >= c["learned"]), None)
    return {"rule": [FEATURES[k] for k in rule], "seed": seed, "T": T, "bits": bits, "steps": step, "ev": ev}


def jobs(c):
    n = len(FEATURES)
    for seed in c["seeds"]:
        for rule in [(i,) for i in range(n)] + list(itertools.combinations(range(n), 2)):
            yield rule, seed


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--shard", default="0/1"); a = ap.parse_args()
    c = json.load(open(a.config)); dev = "mps" if torch.backends.mps.is_available() else "cpu"
    k, n = map(int, a.shard.split("/")); torch.set_num_threads(max(1, (os.cpu_count() or 1) // n))
    raw = os.path.join(a.out, "raw"); os.makedirs(raw, exist_ok=True)
    path = os.path.join(raw, a.model.replace("/", "__") + f".{k}of{n}.jsonl")
    done = {(tuple(x["rule"]), x["seed"]) for x in map(json.loads, open(path))} if os.path.exists(path) else set()
    tok = load_tok(a.model); m = Clf(a.model).to(dev); state = {k: v.detach().clone() for k, v in m.state_dict().items()}
    todo = [(r, s) for q, (r, s) in enumerate(jobs(c)) if q % n == k and (tuple(FEATURES[k] for k in r), s) not in done]
    if a.limit:
        todo = todo[:a.limit]
    t0 = time.time()
    for q, (rule, seed) in enumerate(todo):
        x = run(m, state, tok, rule, seed, c, dev)
        with open(path, "a") as f:
            f.write(json.dumps(x) + "\n")
        if dev == "mps":
            torch.mps.empty_cache()
        last = x["ev"][-1]
        print(f"{q + 1}/{len(todo)} {time.time() - t0:.0f}s {'+'.join(x['rule'])} s{seed} T={x['T']} bits={x['bits']:.0f} steps={x['steps']} last={last[1:] if len(rule) == 1 else last[1:2]}", flush=True)


if __name__ == "__main__":
    main()
