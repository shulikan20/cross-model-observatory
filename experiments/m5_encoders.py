"""M5 (Block M): do masked-LM encoders (no left-to-right objective) line up with image-only vision models on
kinds of spatial relation like the autoregressive LMs do (G3b / H-033)? FINDINGS 2026-12-14 M5 expectations.

Encoders: BERT-base-cased, RoBERTa-base, and a random-init BERT (floor). Size-matched autoregressive comparison:
pythia160m (extracted with the standard causal-LM extractor into the same cache).
State per sentence = the last token of the second object word (the sentence ends with it; same definition as the
LM cache's 'subj' state), at layer round(0.5 L) of hidden_states (0 = embeddings), bf16 forward, float64 analysis.
Saved to cache/relations_words_v1/enc_<name>.npz as h [n_facts, d] in lm_facts order.

    python3 -m experiments.m5_encoders extract     # Mac (needs the G3b caches)
    python3 -m experiments.p2_relations analyse --v2 --split explore --lms <...> --tag m5
"""
import argparse
import os

import numpy as np
import torch

from experiments.p2_relations import WCACHE, lm_facts
from lab.data.relations import stimuli
from lab.runs import Logger

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ENCODERS = {"bert": ("google-bert/bert-base-cased", "cd5ef92a9fb2f889e972770a36d4ed042daf221e"),
            "roberta": ("FacebookAI/roberta-base", "e2da8e2f811d1448a5b465c236feacd80ffbac7b")}


@torch.no_grad()
def extract_enc(name, facts, log, bs=64):
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    out = os.path.join(WCACHE, f"enc_{name}.npz")
    if os.path.exists(out):
        log(f"[m5] cache hit {out}"); return
    base, rand = (name[5:], True) if name.startswith("rand-") else (name, False)
    hf, rev = ENCODERS[base]
    tok = AutoTokenizer.from_pretrained(hf, revision=rev)
    if rand:
        torch.manual_seed(1234); model = AutoModel.from_config(AutoConfig.from_pretrained(hf, revision=rev))
    else:
        model = AutoModel.from_pretrained(hf, revision=rev)
    model = model.to(torch.bfloat16).eval()
    L = model.config.num_hidden_layers; lay = int(round(0.5 * L))
    H = []
    for i in range(0, len(facts), bs):
        ch = facts[i: i + bs]
        enc = tok([f["prompt"] for f in ch], return_tensors="pt", padding=True, return_offsets_mapping=True)
        off = enc.pop("offset_mapping")
        hs = model(**enc, output_hidden_states=True).hidden_states[lay].float()
        for k, f in enumerate(ch):
            end = f["subj_end"]
            pos = [t for t in range(off.shape[1]) if off[k, t, 1] > off[k, t, 0] and off[k, t, 0] < end <= off[k, t, 1]]
            if not pos:  # the word's last char is inside the last real token before the special token
                pos = [int(max(t for t in range(off.shape[1]) if off[k, t, 1] > 0))]
            H.append(hs[k, pos[0]].numpy())
    np.savez(out, h=np.stack(H).astype(np.float32), layer=lay, L=L)
    log(f"[m5] {name}: {len(H)} facts, layer {lay}/{L}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["extract"])
    ap.parse_args()
    log = Logger(os.path.join(ROOT, "runs", "p2-relations", "log.txt"))
    facts = lm_facts(stimuli())  # the LM cache follows v1's scene order (load_feats maps v2 scenes onto it)
    for n in ("bert", "roberta", "rand-bert"):
        extract_enc(n, facts, log)
    from lab.extract import extract
    extract("pythia160m", facts, os.path.join(WCACHE, "pythia160m"), batch_size=64, log=log)
    log("[m5] extract done")


if __name__ == "__main__":
    main()
