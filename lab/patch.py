"""Batched greedy decoding with an optional single-position residual-stream patch.

The patch overwrites hidden_states[layer][b, pos_b] with vec_b during the prompt
(prefill) pass only. Decoding then continues from the patched KV cache, so exactly
one hidden state per prompt is replaced (as in Plato's Key).
"""
from __future__ import annotations

import contextlib

import torch

from .models import hook_module


@contextlib.contextmanager
def patch_hidden(model, layer: int, positions, vectors):
    """positions: LongTensor [B] absolute positions in the padded prefill input (-1 = no patch).
    vectors: Tensor [B, d]. Active only on forward calls whose seq length > 1 (prefill)."""
    mod = hook_module(model, layer)
    state = {"fired": 0}

    def hook(module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        if hs.shape[1] <= 1:
            return output
        hs = hs.clone()
        b = torch.nonzero(positions >= 0).flatten()
        if len(b):
            hs[b, positions[b]] = vectors[b].to(hs.dtype).to(hs.device)
        state["fired"] += 1
        if isinstance(output, tuple):
            return (hs,) + tuple(output[1:])
        return hs

    h = mod.register_forward_hook(hook)
    try:
        yield state
    finally:
        h.remove()


def encode_batch(tok, prompts, device):
    """Left-padded batch of models.encode(prompt) (prefix token + prompt tokens)."""
    from .models import encode
    seqs = [encode(tok, p) for p in prompts]
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, T - len(s):] = torch.tensor(s)
        mask[i, T - len(s):] = 1
    return ids.to(device), mask.to(device)


@torch.no_grad()
def greedy(model, input_ids, attention_mask, max_new_tokens: int, output_hidden_states=False):
    """Manual greedy loop with KV cache and explicit position ids (left padding safe).
    Returns (new_token_ids [B, T], prefill_hidden_states or None)."""
    pos = (attention_mask.cumsum(-1) - 1).clamp(min=0)
    out = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=pos,
                use_cache=True, output_hidden_states=output_hidden_states)
    hidden = out.hidden_states if output_hidden_states else None
    past = out.past_key_values
    nxt = out.logits[:, -1].argmax(-1)
    toks = [nxt]
    last_pos = pos[:, -1]
    mask = attention_mask
    for _ in range(max_new_tokens - 1):
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
        last_pos = last_pos + 1
        out = model(input_ids=nxt[:, None], attention_mask=mask, position_ids=last_pos[:, None],
                    past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1)
        toks.append(nxt)
    return torch.stack(toks, dim=1), hidden
