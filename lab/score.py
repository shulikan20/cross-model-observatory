"""Teacher-forced scoring of candidate answers: sum log P(" " + candidate | prompt)."""
from __future__ import annotations

import numpy as np
import torch

from .models import encode


@torch.no_grad()
def candidate_logprobs(model, tok, prompts, candidates, batch_size=64):
    """prompts[i] paired with candidates[i] (strings). Returns summed log-prob per pair."""
    dev = next(model.parameters()).device
    n = len(prompts)
    p_ids = [encode(tok, p) for p in prompts]
    c_ids = [tok(" " + c, add_special_tokens=False)["input_ids"] for c in candidates]
    seqs = [a + b for a, b in zip(p_ids, c_ids)]
    order = np.argsort([len(s) for s in seqs], kind="stable")
    out = np.zeros(n)
    pad = tok.pad_token_id
    for bi in range(0, n, batch_size):
        idx = order[bi: bi + batch_size]
        T = max(len(seqs[j]) for j in idx)
        ids = torch.full((len(idx), T), pad, dtype=torch.long)
        mask = torch.zeros((len(idx), T), dtype=torch.long)
        for k, j in enumerate(idx):  # left padding
            s = seqs[j]
            ids[k, T - len(s):] = torch.tensor(s)
            mask[k, T - len(s):] = 1
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        logits = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), position_ids=pos.to(dev)).logits.float()
        lp = torch.log_softmax(logits, -1).cpu()
        for k, j in enumerate(idx):
            L = len(c_ids[j])
            tgt = torch.tensor(c_ids[j])
            # logits at position t predict token t+1; candidate occupies the last L positions
            rows = lp[k, T - L - 1: T - 1]
            out[j] = rows.gather(1, tgt[:, None]).sum().item()
    return out
