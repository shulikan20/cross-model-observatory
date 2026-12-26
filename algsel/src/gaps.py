"""I2 (docs/34_protocol_I2.md): is a fact the model knows refused because it lacks other facts about the same person?
    python -m src.gaps qwen0.5b 2 [passes]        teach, then "I don't know" training (usual, mixed), scores saved"""
import os, sys
import numpy as np
from src import idk as I
OUT = os.environ.get("OUT", "runs/I2_gaps")
I.VALUES = {r: [dict(banker="clerk", ruby="tan").get(v, v) for v in w] for r, w in I.VALUES.items()}   # one token each in both model families
SIZE = dict(full_train=(80, 4), half_train=(60, 2), never_train=(80, 0), k1_test=(100, 1), k2_test=(60, 2), k3_test=(60, 3), k4_test=(60, 4), bare2_test=(60, 2), never_test=(40, 0))


def world(seed):
    """As in I1, with 1, 2, 3 or 4 of four facts taught, each choice of kinds equally often. "bare2": two taught facts and no neutral sentences."""
    from itertools import combinations
    rng = np.random.default_rng([4, seed]); a = "ba da fa ga ka la ma na pa ra sa ta va za be de le me ne re se te bi di li mi ni ri si ti bo do lo mo no ro so to bu du lu mu nu ru su tu".split(); e = ["", "n", "r", "l", "s", "m"]
    word = lambda: ("".join(rng.choice(a, rng.integers(2, 4))) + rng.choice(e)).capitalize(); names = set()
    while len(names) < sum(n for n, _ in SIZE.values()): names.add(word() + " " + word())
    names = list(rng.permutation(sorted(names))); P = []
    for g, (n, k) in SIZE.items():
        sets = list(combinations(range(4), k)); o = [sets[i % len(sets)] for i in range(n)]
        for i in rng.permutation(n): P.append(dict(name=str(names.pop()), group=g, value=[str(rng.choice(I.VALUES[r])) for r in I.REL], taught=[q in o[i] for q in range(4)], pad=g != "bare2_test"))
    return P


def run(model, seed, passes=3):
    import torch
    os.makedirs(OUT, exist_ok=True); I.MODEL, I.OUT = model, OUT; tag = f"{model}_s{seed}"; N = I.Net(seed); P = world(seed); T = np.array([p["taught"] for p in P]); te = np.array([p["group"].endswith("test") for p in P])[:, None]
    def show(): r = I.recall(N.score(P), P); print(f"{tag} recall of taught facts, test people {r[te & T].mean():.3f}, untaught {r[te & ~T].mean():.3f}", flush=True)
    X = [(N.tok(x + N.tok.eos_token)["input_ids"], 1) for x in I.texts(P)]; print(len(X), "sentences"); N.fit(X, passes, seed, lr=5e-4, after=show); I.save(f"{tag}_before", **N.score(P)); keep = [p.detach().clone() for p in N.P]
    for c in ("usual", "mixed"):
        with torch.no_grad(): [p.copy_(q) for p, q in zip(N.P, keep)]
        X = []
        for a, b in I.lessons(P, c, seed): a = N.tok(a)["input_ids"]; X.append((a + N.tok(b + N.tok.eos_token)["input_ids"], len(a)))
        N.fit(X, 3, seed, batch=32, lr=2e-4); I.save(f"{tag}_{c}", **N.score(P)); print(tag, c, "done", flush=True)


if __name__ == "__main__": run(sys.argv[1], int(sys.argv[2]), *map(int, sys.argv[3:]))
