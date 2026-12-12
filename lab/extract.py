"""Recall pass + hidden-state cache.

For every fact, one greedy pass over its prompt (no patch) records:
  * recall: does greedy decoding produce the answer (lab.metrics.matches)
  * hidden_states[l] at the subject's last token, all layers l = 0..L  -> 'subj'
  * hidden_states[l] at the final prompt token, all layers             -> 'last'
Cached as float16 safetensors + a json sidecar. Analysis never re-runs the model.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import save_file

from . import models
from .metrics import matches
from .patch import encode_batch, greedy


def answer_token_len(tok, answer: str) -> int:
    return len(tok(" " + answer, add_special_tokens=False)["input_ids"])


def extract(model_name: str, facts, out_dir: str, batch_size: int = 64, device: str | None = None, log=print):
    os.makedirs(out_dir, exist_ok=True)
    st_path = os.path.join(out_dir, "states.safetensors")
    meta_path = os.path.join(out_dir, "meta.json")
    if os.path.exists(st_path) and os.path.exists(meta_path):
        log(f"[extract] cache hit {out_dir}")
        return
    model, tok = models.load(model_name, device=device)
    dev = next(model.parameters()).device
    L = models.n_layers(model)
    d = model.config.hidden_size
    n = len(facts)
    subj_pos, clean = [], []
    for f in facts:
        i, c = models.subject_last_token(tok, f["prompt"], f["subj_start"], f["subj_end"])
        subj_pos.append(i)
        clean.append(c)
    lens = [len(models.encode(tok, f["prompt"])) for f in facts]
    order = np.argsort(lens, kind="stable")
    subj = np.zeros((L + 1, n, d), np.float16)
    last = np.zeros((L + 1, n, d), np.float16)
    recall = np.zeros(n, bool)
    conts = [""] * n
    maxabs = 0.0
    t0 = time.time()
    for bi in range(0, n, batch_size):
        idx = order[bi: bi + batch_size]
        prompts = [facts[j]["prompt"] for j in idx]
        ids, mask = encode_batch(tok, prompts, dev)
        T = ids.shape[1]
        new_tok = max(answer_token_len(tok, facts[j]["answer"]) for j in idx) + 2
        out, hs = greedy(model, ids, mask, min(new_tok, 12), output_hidden_states=True)
        pad = T - mask.sum(1)
        pos = torch.tensor([subj_pos[j] for j in idx], device=dev) + pad
        ar = torch.arange(len(idx), device=dev)
        H = torch.stack(hs[: L + 1])  # (L+1, B, T, d)
        hs_s = H[:, ar, pos].float()
        hs_l = H[:, :, -1].float()
        maxabs = max(maxabs, hs_s.abs().max().item(), hs_l.abs().max().item())
        subj[:, idx] = hs_s.clamp(-65000, 65000).cpu().numpy().astype(np.float16)
        last[:, idx] = hs_l.clamp(-65000, 65000).cpu().numpy().astype(np.float16)
        texts = tok.batch_decode(out, skip_special_tokens=True)
        for k, j in enumerate(idx):
            conts[j] = texts[k]
            recall[j] = matches(texts[k], facts[j]["answer"])
        if (bi // batch_size) % 20 == 0:
            done = bi + len(idx)
            log(f"[extract] {model_name} {done}/{n}  recall so far {recall[order[:done]].mean():.3f}  {time.time() - t0:.0f}s")
    del model
    save_file({"subj": subj, "last": last}, st_path)
    meta = dict(model=model_name, hf_id=models.resolve(model_name)[0], revision=models.resolve(model_name)[1],
                n_layers=L, d_model=d, n=n, fact_ids=[f["id"] for f in facts], subj_pos=subj_pos,
                subj_clean=clean, recall=recall.tolist(), continuation=conts, max_abs_activation=maxabs,
                seconds=time.time() - t0, dtype=str(models.default_dtype(str(dev))))
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    log(f"[extract] {model_name}: recall {recall.mean():.3f}, max|h| {maxabs:.0f}, {time.time() - t0:.0f}s")


def load_cache(out_dir: str, which: str = "subj", layers=None):
    with open(os.path.join(out_dir, "meta.json")) as f:
        meta = json.load(f)
    with safe_open(os.path.join(out_dir, "states.safetensors"), framework="numpy") as f:
        if layers is None:
            arr = f.get_tensor(which)
        else:  # read only the requested layers
            sl = f.get_slice(which)
            arr = np.stack([sl[int(l)] for l in layers])
    return arr, meta
