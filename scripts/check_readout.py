"""Sanity check (D-046): last_logprobs (fp32 unembedding + model's logit transform) must agree with the
model's own forward logits. Usage: python3 scripts/check_readout.py <model>. Exits 1 on mismatch."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from experiments.p2_rule_locus import last_logprobs
from lab import models

name = sys.argv[1]
model, tok = models.load(name)
dev = next(model.parameters()).device
worst = 0.0
for p in ["The capital of France is", "Rule: answer the larger number. 3 and 8 ->", "2 + 2 ="]:
    ids = torch.tensor([models.encode(tok, p)], device=dev)
    with torch.no_grad():
        ref = torch.log_softmax(model(input_ids=ids).logits[:, -1].float(), -1)
        ours = last_logprobs(model, ids)
    top = ref[0].topk(20).indices
    d = (ref[0, top] - ours[0, top]).abs().max().item()
    agree = ref[0].argmax().item() == ours[0].argmax().item()
    worst = max(worst, d)
    print(f"{p!r}: top1 agree={agree}  max|dlogp| over ref top20={d:.4f}  top1={tok.decode([ref[0].argmax().item()])!r}")
print(f"worst {worst:.4f}")
sys.exit(0 if worst < 0.15 else 1)  # bf16 forward logits are quantised ~0.1 nat; ours is fp32
