"""Model organisms (D-044, M3): tiny causal transformers trained from scratch on a synthetic world with KNOWN latent
variables, so that analysis methods can be checked against ground truth and data overlap can be controlled.

World: N entities, each with a hidden magnitude (a fixed random permutation of 0..N-1). Four rules over a pair
(a, b): MAX, MIN (size criterion) and FIRST, SECOND (position criterion). A training sequence is
    [BOS, RULE, a, b, ARROW, answer]
and the loss is on the answer token only. The model can only solve unseen pairs under MAX/MIN by representing
the latent magnitude.

Data conditions (which pairs a model is trained on; all rules, both operand orders):
  'all'   a random 70% of entity pairs (held-out pairs are the rest)
  'near'  only pairs whose magnitude gap <= near_gap (adjacent-ish), so far pairs need transitive inference
Evaluation pairs: magnitude gap >= far_gap and NOT trained in either condition.
"""
from __future__ import annotations

import itertools
import math
import random

import numpy as np
import torch
import torch.nn as nn

RULES = ["MAX", "MIN", "FIRST", "SECOND"]


class World:
    def __init__(self, n=16, seed=0, near_gap=2, far_gap=5, frac_all=0.7):
        rng = random.Random(seed)
        self.n = n
        self.mag = list(range(n)); rng.shuffle(self.mag)  # mag[e] = latent magnitude of entity e
        self.vocab = ["BOS", "ARROW"] + RULES + [f"E{i}" for i in range(n)]
        self.tid = {t: i for i, t in enumerate(self.vocab)}
        pairs = [(a, b) for a, b in itertools.combinations(range(n), 2)]
        gap = lambda p: abs(self.mag[p[0]] - self.mag[p[1]])  # noqa: E731
        self.eval_pairs = [p for p in pairs if gap(p) >= far_gap]
        rng.shuffle(self.eval_pairs)
        self.eval_pairs = self.eval_pairs[: len(self.eval_pairs) // 2]  # half of the far pairs are held out
        held = set(self.eval_pairs)
        rest = [p for p in pairs if p not in held]
        rng.shuffle(rest)
        self.train_pairs = {"all": rest[: int(frac_all * len(pairs))],
                            "near": [p for p in rest if gap(p) <= near_gap]}
        # disjoint partial views of the same world (added 2026-12-15 ~18:00, before any alignment measurement):
        # two non-overlapping halves of the non-evaluation pairs
        half = len(rest) // 2
        self.train_pairs["A"], self.train_pairs["B"] = rest[:half], rest[half:]
        # tuning set: far pairs that are not evaluation pairs and that 'near' never trains on (never use eval to tune)
        self.val_pairs = [p for p in rest if gap(p) >= far_gap]

    def answer(self, rule, a, b):
        if rule == "MAX":
            return a if self.mag[a] > self.mag[b] else b
        if rule == "MIN":
            return a if self.mag[a] < self.mag[b] else b
        return a if rule == "FIRST" else b

    def seq(self, rule, a, b):
        t = self.tid
        return [t["BOS"], t[rule], t[f"E{a}"], t[f"E{b}"], t["ARROW"], t[f"E{self.answer(rule, a, b)}"]]

    def dataset(self, pairs, rules=RULES):
        X = [self.seq(r, a, b) for (x, y) in pairs for (a, b) in ((x, y), (y, x)) for r in rules]
        return torch.tensor(X, dtype=torch.long)


class Block(nn.Module):
    def __init__(self, d, h, f):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, h, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, f), nn.GELU(), nn.Linear(f, d))

    def forward(self, x, mask):
        y = self.ln1(x)
        x = x + self.att(y, y, y, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class TinyLM(nn.Module):
    """Pre-norm causal transformer. hooks: residual stream after each block, editable via `edit`."""

    def __init__(self, vocab, d=64, h=4, layers=2, f=256, T=6):
        super().__init__()
        self.emb, self.pos = nn.Embedding(vocab, d), nn.Parameter(torch.zeros(T, d))
        self.blocks = nn.ModuleList([Block(d, h, f) for _ in range(layers)])
        self.lnf, self.out = nn.LayerNorm(d), nn.Linear(d, vocab)
        self.register_buffer("mask", torch.triu(torch.full((T, T), float("-inf")), 1))

    def forward(self, ids, edit=None, return_states=False):
        """edit: (layer, fn) with fn(h)->h applied to the residual after block `layer` (layer = -1: embeddings)."""
        T = ids.shape[1]
        x = self.emb(ids) + self.pos[:T]
        states = [x]
        if edit is not None and edit[0] == -1:
            x = edit[1](x)
        for i, b in enumerate(self.blocks):
            x = b(x, self.mask[:T, :T])
            if edit is not None and edit[0] == i:
                x = edit[1](x)
            states.append(x)
        logits = self.out(self.lnf(x))
        return (logits, states) if return_states else logits


def train(world, cond, seed, steps=6000, bs=256, lr=3e-3, d=64, layers=2, log=None, wd=0.01):
    torch.manual_seed(seed); np.random.seed(seed)
    m = TinyLM(len(world.vocab), d=d, layers=layers)
    X = world.dataset(world.train_pairs[cond])
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 200) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    g = torch.Generator().manual_seed(seed)
    for s in range(steps):
        b = X[torch.randint(len(X), (bs,), generator=g)]
        loss = nn.functional.cross_entropy(m(b[:, :-1])[:, -1], b[:, -1])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if log and (s % 1000 == 0 or s == steps - 1):
            log(f"[org] {cond} seed {seed} step {s} loss {loss.item():.4f}")
    m.eval()
    return m


@torch.no_grad()
def accuracy(m, world, pairs, rules=RULES):
    out = {}
    for r in rules:
        X = world.dataset(pairs, [r])
        out[r] = float((m(X[:, :-1])[:, -1].argmax(-1) == X[:, -1]).float().mean())
    return out
