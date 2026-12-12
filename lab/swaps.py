"""Swap construction and batched patched evaluation."""
from __future__ import annotations

import numpy as np

from . import memo
import torch

from .extract import answer_token_len
from .models import encode
from .metrics import matches, normalize
from .patch import encode_batch, greedy, patch_hidden
from .data.counterfact import leaks


def build_swaps(facts, eligible_ids, split: str, rng, max_n: int | None = None):
    """For each target fact S (eligible, in split) pick a source S' of the same relation,
    same split, eligible, different (normalised) answer, different subject, and whose answer
    does not occur in S's prompt. Returns list of (S_id, S'_id)."""
    by_id = {f["id"]: f for f in facts}
    pool = {}
    for i in sorted(eligible_ids):
        f = by_id[i]
        if f["split"] == split:
            pool.setdefault(f["relation"], []).append(i)
    swaps = []
    for rel, ids in sorted(pool.items()):
        for s in ids:
            fs = by_id[s]
            cands = [t for t in ids if t != s and normalize(by_id[t]["answer"]) != normalize(fs["answer"])
                     and normalize(by_id[t]["subject"]) != normalize(fs["subject"])
                     and not leaks(by_id[t]["answer"], fs["prompt"])]
            if cands:
                swaps.append((s, int(cands[rng.integers(len(cands))])))
    if max_n is not None and len(swaps) > max_n:
        keep = rng.choice(len(swaps), size=max_n, replace=False)
        swaps = [swaps[k] for k in sorted(keep)]
    return swaps


@torch.no_grad()
def run_patched(model, tok, prompts, subj_pos, vectors, layer, answers, batch_size=64, extra_answers=None):
    """Patch hidden_states[layer] at each prompt's subject position with vectors[i] (None = no patch)
    and greedy-decode. Returns (hit [n] bool vs `answers`, hit_extra [n] bool vs `extra_answers`, continuations)."""
    dev = next(model.parameters()).device
    n = len(prompts)
    d = model.config.hidden_size
    lens = np.array([len(encode(tok, p)) for p in prompts])
    order = np.argsort(lens, kind="stable")
    conts = [""] * n
    for bi in range(0, n, batch_size):
        idx = order[bi: bi + batch_size]
        ids, mask = encode_batch(tok, [prompts[j] for j in idx], dev)
        T = ids.shape[1]
        pad = (T - mask.sum(1)).cpu()
        pos = torch.tensor([subj_pos[j] for j in idx]) + pad
        vec = torch.zeros(len(idx), d)
        for k, j in enumerate(idx):
            if vectors[j] is None:
                pos[k] = -1
            else:
                vec[k] = torch.as_tensor(np.asarray(vectors[j], dtype=np.float32))
        new_tok = max(answer_token_len(tok, answers[j]) for j in idx) + 2
        if extra_answers is not None:
            new_tok = max(new_tok, max(answer_token_len(tok, extra_answers[j]) for j in idx) + 2)
        n_new = min(new_tok, 12)
        mk = memo.key("run_patched", getattr(model.config, "_name_or_path", ""),
                      getattr(model.config, "_commit_hash", ""), str(next(model.parameters()).dtype), layer, n_new,
                      [prompts[j] for j in idx], pos.tolist(), vec.numpy())
        cached = memo.load(mk)
        if cached is None:
            with patch_hidden(model, layer, pos.to(dev), vec.to(dev)):
                out, _ = greedy(model, ids, mask, n_new)
            cached = tok.batch_decode(out, skip_special_tokens=True)
            memo.save(mk, cached)
        for k, t in zip(idx, cached):
            conts[k] = t
    hit = np.array([matches(c, a) for c, a in zip(conts, answers)])
    hit2 = None if extra_answers is None else np.array([matches(c, a) for c, a in zip(conts, extra_answers)])
    return hit, hit2, conts
