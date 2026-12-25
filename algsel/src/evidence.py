"""R3: easy but imperfect rule against a harder exact one. Do different examples or training steps decide the switch?
The label is the hard rule. The easy rule agrees with it except for a share eps. The model sees N different sentences,
repeated in fresh random order (N = 0: every sentence is new).

    python -m src.evidence --config configs/R3_explore.json --out runs/R3_explore --shard 0/4
"""
import argparse, itertools, json, os, random, time
import torch
import torch.nn.functional as F
from src import rule_choice as R

IDX = {f: i for i, f in enumerate(R.FEATURES)}


def make(n, r, easy, hard, wrong):
    """n sentences, label = hard; easy equals the label except in the sentences marked in `wrong` (list of n booleans)."""
    B = [[r.randint(0, 1) for _ in R.FEATURES] for _ in range(n)]
    for b, w in zip(B, wrong):
        b[easy] = b[hard] ^ int(w)
    return [R.sentence(b, r) for b in B], [b[hard] for b in B]


def pool(N, eps, r, easy, hard):
    k = round(eps * N); wrong = [True] * k + [False] * (N - k); r.shuffle(wrong)
    return (*make(N, r, easy, hard, wrong), wrong)


def stream(N, eps, batch, r, easy, hard):
    """Endless batches (sentences, labels). N = 0: always new, each wrong with chance eps."""
    if N == 0:
        while True:
            yield make(batch, r, easy, hard, [r.random() < eps for _ in range(batch)])
    s, y, _ = pool(N, eps, r, easy, hard); q = []
    while True:
        while len(q) < batch:
            o = list(range(N)); r.shuffle(o); q += o
        i, q = q[:batch], q[batch:]
        yield [s[k] for k in i], [y[k] for k in i]


def run(model, state, tok, easy, hard, eps, N, seed, c):
    model.load_state_dict(state); model.train(); r = random.Random(f"train-{seed}"); e = random.Random(f"eval-{seed}")
    enc = lambda s: {k: v for k, v in tok(s, return_tensors="pt", padding=True).items() if k in ("input_ids", "attention_mask")}  # noqa: E731
    test = {}
    for name, w in (("agree", False), ("conflict", True)):
        s, y = make(c["n_eval"], e, easy, hard, [w] * c["n_eval"]); test[name] = (enc(s), torch.tensor(y))
    own = None
    if "stop_loss" in c:  # train until the pool is fitted, its exceptions included; the same pool as in stream()
        s, y, w = pool(N, eps, random.Random(f"train-{seed}"), easy, hard); own = (enc([a for a, x in zip(s, w) if x]), torch.tensor([b for b, x in zip(y, w) if x]))
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=0.0); it = stream(N, eps, c["batch"], r, easy, hard); ev, run_loss, calm = [], 0.0, 0
    for step in range(1, c["steps"] + 1):
        s, y = next(it); loss = F.cross_entropy(model(enc(s)), torch.tensor(y)); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); run_loss += float(loss.detach())
        if step % c["every"] == 0:
            with torch.no_grad():
                a = [float((model(x).argmax(1) == t).float().mean()) for x, t in (test["agree"], test["conflict"])]
                fit = float((model(own[0]).argmax(1) == own[1]).float().mean()) if own else None
            ev.append([step, *a, run_loss / c["every"], fit])
            calm = calm + 1 if own and fit >= .98 and run_loss / c["every"] < c["stop_loss"] else 0; run_loss = 0.0
            if calm >= c.get("calm", 5):
                break
    return {"easy": R.FEATURES[easy], "hard": R.FEATURES[hard], "eps": eps, "N": N, "seed": seed, "k": round(eps * N), "fitted": calm >= c.get("calm", 5), "ev": ev}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); ap.add_argument("--shard", default="0/1"); a = ap.parse_args()
    c = json.load(open(a.config)); k, n = map(int, a.shard.split("/")); torch.set_num_threads(int(os.environ.get("THREADS", 0)) or max(1, (os.cpu_count() or 1) // n))
    os.makedirs(a.out + "/raw", exist_ok=True); path = f"{a.out}/raw/{k}of{n}.jsonl"; key = lambda x: (x["easy"], x["hard"], x["eps"], x["N"], x["seed"])  # noqa: E731
    done = {key(json.loads(x)) for x in open(path)} if os.path.exists(path) else set()
    if "cells" in c:
        J = [(e, h, K / N, N, s) for s, (N, K), (e, h) in itertools.product(c["seeds"], c["cells"], c["pairs"])]
    else:
        J = [(e, h, eps, N, s) for s, N, eps, (e, h) in itertools.product(c["seeds"], c["N"], c["eps"], c["pairs"])]
    todo = [j for q, j in enumerate(J) if q % n == k and j not in done]
    tok = R.load_tok(c["model"]); m = R.Clf(c["model"]); st = {q: v.detach().clone() for q, v in m.state_dict().items()}; t0 = time.time()
    for q, (e, h, eps, N, s) in enumerate(todo):
        x = run(m, st, tok, IDX[e], IDX[h], eps, N, s, c)
        with open(path, "a") as f:
            f.write(json.dumps(x) + "\n")
        print(f"{q + 1}/{len(todo)} {time.time() - t0:.0f}s {e}>{h} eps={eps} N={N}", flush=True)


if __name__ == "__main__":
    main()
