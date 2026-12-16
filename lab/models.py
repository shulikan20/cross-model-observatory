"""Model loading with pinned revisions, layer access, and subject-token location.

Layer convention used everywhere in this repo: layer index l refers to
`output_hidden_states[l]`, i.e. l=0 is the embedding output and l (1..L) is the
output of decoder block l-1 (the residual stream after that block).
"""
from __future__ import annotations

import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "qwen1.5b": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "smollm1.7b": ("HuggingFaceTB/SmolLM2-1.7B", "effd688a12921b4cc83e3312b6feb579f70f9c71"),
    "olmo1b": ("allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf"),
    "qwen3b": ("Qwen/Qwen2.5-3B", "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"),
    # phase 2 population (CLAUDE.md section 5)
    # R1-X-1 (Chen et al. reproduction, D-053): deduped Pythia as in the paper
    "gpt2": ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"),
    "gpt2-medium": ("openai-community/gpt2-medium", "6dcaa7a952f72f9298047fd5137cd6e4f05f41da"),
    "pythia70m-dd": ("EleutherAI/pythia-70m-deduped", "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"),
    "pythia160m-dd": ("EleutherAI/pythia-160m-deduped", "582159a2dfe3e712a8d47ae83dec95ae3bde8e7e"),
    "qwen0.5b": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
    "smollm360m": ("HuggingFaceTB/SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),
    "pythia160m": ("EleutherAI/pythia-160m", "50f5173d932e8e61f858120bcb800b97af589f46"),
    "pythia410m": ("EleutherAI/pythia-410m", "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"),
    "pythia1.4b": ("EleutherAI/pythia-1.4b", "fedc38a16eea3bd36a96b906d78d11d2ce18ed79"),
    # added 2026-12-16 (E3b): PolyPythia independent training seeds; revision = step143000 commit
    "pythia160m-s1": ("EleutherAI/pythia-160m-seed1", "55b3cacda157ace46fb7f6f5118d79f230fb8158"),
    "pythia160m-s2": ("EleutherAI/pythia-160m-seed2", "119737fa89f0d5cf8088e07b7f70f6434cb665dc"),
    "pythia160m-s3": ("EleutherAI/pythia-160m-seed3", "792e6e4c7cbbfe79a250e8d5f5c89537121e56cc"),
    "pythia160m-s4": ("EleutherAI/pythia-160m-seed4", "9049ed723bba220b41bae58725f5ee9f221322d1"),
    "pythia410m-s1": ("EleutherAI/pythia-410m-seed1", "a77e7d87906f1c77138c009121f9d6439144663c"),
    "pythia410m-s2": ("EleutherAI/pythia-410m-seed2", "8f8a4fabfcd5f2504ee550cb33771760d6cec419"),
    "pythia160m-s5": ("EleutherAI/pythia-160m-seed5", "136e28f5754844117feff903009c193ac3af15b7"),
    "pythia160m-s6": ("EleutherAI/pythia-160m-seed6", "cc0bc22203105a63ea46f05c42770961b19d86d3"),
    "pythia160m-s7": ("EleutherAI/pythia-160m-seed7", "61c1e84bc17e4e117573c35142e2fe7e5f5e81c2"),
    "pythia160m-s8": ("EleutherAI/pythia-160m-seed8", "495b1616a6a8d724c836e1b7e32db9868329a251"),
    "pythia160m-s9": ("EleutherAI/pythia-160m-seed9", "e4c3c2c9bfdc416c1d7445689bc38122a5555ebf"),
    "pythia410m-s3": ("EleutherAI/pythia-410m-seed3", "83438f87adb388fb205a83ad516e3b349b5cfcba"),
    "pythia410m-s4": ("EleutherAI/pythia-410m-seed4", "b122bdb9065e19909d34653da26e06e49fd4ded2"),
    "pythia410m-s5": ("EleutherAI/pythia-410m-seed5", "b9156c2847b0e50f298706af140656bbf0b7cf06"),
    "pythia410m-s6": ("EleutherAI/pythia-410m-seed6", "36a33e1487d89429085aec228a9ccfe831271243"),
    "pythia410m-s7": ("EleutherAI/pythia-410m-seed7", "4c83aca7bf06be6061797566759d4cf370307b7b"),
    "pythia410m-s8": ("EleutherAI/pythia-410m-seed8", "b3d0ef9e3205c5f235e44c7b8e8791ce04301452"),
    "pythia410m-s9": ("EleutherAI/pythia-410m-seed9", "6155dcb7e1a9080a5cb61d0ef1f8041e91b5cc7a"),
    # added 2026-12-15: candidate held-out families for RQ1 (ungated; screened for competence before use)
    "stablelm1.6b": ("stabilityai/stablelm-2-1_6b", "f499ead74c53749bd93cebc6ce8bc0d7bdf1eaef"),
    "falcon1b": ("tiiuae/Falcon3-1B-Base", "cb37ef3559b157b5c9d9226296ba01a5162da1f7"),
    "falcon3b": ("tiiuae/Falcon3-3B-Base", "092c29e3114ff551bd06b93b85424cdb525d227c"),
    # gated (user granted access on the Mac, 2026-12-15; D-046). Llama pending licence approval.
    "gemma2b": ("google/gemma-2-2b", "c5ebcd40d208330abc697524c919956e692655cf"),
    "llama3b": ("meta-llama/Llama-3.2-3B", "13afe5124825b4f3751f836b40dafda64c1ed062"),
}
# random-initialisation floor: same architecture and tokenizer as the base model, weights from config only
# (seeded). Name "rand:<base>". Pythia checkpoints: "<pythia name>@step<N>" (revision = that branch).
RANDOM_SEED = 1234


# OLMo-2 checkpoints: "olmo1b@step<N>" -> stage-1 branch (D-021).
OLMO_BRANCHES = {"olmo1b": {0: "stage1-step0-tokens0B", 300: "stage1-step300-tokens1B", 10000: "stage1-step10000-tokens21B",
                            30000: "stage1-step30000-tokens63B", 100000: "stage1-step100000-tokens210B",
                            300000: "stage1-step300000-tokens630B", 1000000: "stage1-step1000000-tokens2098B",
                            1907359: "stage1-step1907359-tokens4001B"}}


def default_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def default_dtype(device: str):
    """bf16 by default (standing rule). LAB_DTYPE=float32 overrides it: bf16 degrades small Pythia models
    (D-054: +0.5 nats OWT CE for pythia-160m, +1.9 for pythia-70m-deduped, +0.03 for pythia-410m)."""
    if os.environ.get("LAB_DTYPE") == "float32":
        return torch.float32
    return torch.bfloat16


def rand_seed(name: str) -> int:
    """'rand:<base>' -> RANDOM_SEED (unchanged); 'rand<k>:<base>' -> RANDOM_SEED + k (added 2026-12-16, H-084:
    several random-init seeds are needed as a floor for map-based transfer)."""
    k = name.split(":", 1)[0][4:]
    return RANDOM_SEED + (int(k) if k else 0)


def resolve(name: str):
    """name -> (hf_id, revision, random_init). Supports 'rand:<base>', 'rand<k>:<base>' and '<pythia>@step<N>'."""
    if re.match(r"^rand\d*:", name):
        hf_id, rev = MODELS[name.split(":", 1)[1]]
        return hf_id, rev, True
    if "@step" in name:
        base, step = name.split("@")
        if base in OLMO_BRANCHES:  # OLMo checkpoints live on named branches
            return MODELS[base][0], OLMO_BRANCHES[base][int(step[4:])], False
        return MODELS[base][0], step, False
    hf_id, rev = MODELS[name]
    return hf_id, rev, False


def load(name: str, device: str | None = None, dtype=None):
    hf_id, rev, rand = resolve(name)
    device = device or default_device()
    dtype = dtype or default_dtype(device)
    tok = AutoTokenizer.from_pretrained(hf_id, revision=rev)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if rand:
        from transformers import AutoConfig
        torch.manual_seed(rand_seed(name))
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(hf_id, revision=rev), dtype=dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(hf_id, revision=rev, dtype=dtype)
    model.to(device).eval()
    if device == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)
    return model, tok


def n_layers(model) -> int:
    return model.config.num_hidden_layers


def blocks(model):
    if hasattr(model, "gpt_neox"):  # Pythia
        return model.gpt_neox.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):  # GPT-2 (R1-X-1 confirmatory)
        return model.transformer.h
    return model.model.layers


def embed_module(model):
    if hasattr(model, "gpt_neox"):
        return model.gpt_neox.embed_in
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
