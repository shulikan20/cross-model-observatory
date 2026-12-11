"""Model loading with pinned revisions, layer access, and subject-token location.

Layer convention used everywhere in this repo: layer index l refers to
`output_hidden_states[l]`, i.e. l=0 is the embedding output and l (1..L) is the
output of decoder block l-1 (the residual stream after that block).
"""
from __future__ import annotations

import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "qwen1.5b": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "smollm1.7b": ("HuggingFaceTB/SmolLM2-1.7B", "effd688a12921b4cc83e3312b6feb579f70f9c71"),
    "olmo1b": ("allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf"),
    "qwen3b": ("Qwen/Qwen2.5-3B", "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"),
}


def default_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def default_dtype(device: str):
    return torch.bfloat16


def load(name: str, device: str | None = None, dtype=None):
    hf_id, rev = MODELS[name]
    device = device or default_device()
    dtype = dtype or default_dtype(device)
    tok = AutoTokenizer.from_pretrained(hf_id, revision=rev)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(hf_id, revision=rev, dtype=dtype)
    model.to(device).eval()
    if device == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)
    return model, tok


def n_layers(model) -> int:
    return model.config.num_hidden_layers


def blocks(model):
    return model.model.layers


def embed_module(model):
    return model.model.embed_tokens


def hook_module(model, layer: int):
    """Module whose forward output is hidden_states[layer]."""
    return embed_module(model) if layer == 0 else blocks(model)[layer - 1]


def prefix_id(tok) -> int:
    """Document-boundary token (<|endoftext|> for all four models). Not prepended to prompts:
    Qwen2.5-3B degenerates with it (FINDINGS 2026-12-11, D-012b). Kept for corpus chunking."""
    return tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id


def encode(tok, prompt: str) -> list[int]:
    """Native prompt format: the tokenizer's own special-token convention (none of the four adds a BOS)."""
    return tok(prompt)["input_ids"]


def subject_last_token(tok, prompt: str, subj_start: int, subj_end: int):
    """Index (in encode(tok, prompt)) of the token containing the last subject character.

    Returns (index, clean) where clean=False if that token extends past the subject end
    (the subject's last token is merged with following text)."""
    enc = tok(prompt, return_offsets_mapping=True)
    last_char = subj_end - 1
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if a == b:  # special token
            continue
        if a <= last_char < b:
            return i, b == subj_end
    raise ValueError(f"subject end not found in tokens: {prompt!r}")
