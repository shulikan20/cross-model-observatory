"""Throughput benchmark: greedy decoding of short fact prompts (the M1 workload).
    python scripts/bench.py qwen1.5b      (device auto: mps > cuda > cpu)"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from lab import models  # noqa: E402
from lab.patch import encode_batch, greedy  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "qwen1.5b"
m, tok = models.load(name)
dev = next(m.parameters()).device
prompts = ["The official language of Finland is", "Danielle Darrieux is a citizen of",
           "Toyota Camry is produced by", "The capital of Germany is"] * 32
ids, mask = encode_batch(tok, prompts, dev)
greedy(m, ids, mask, 4)  # warm-up
if dev.type == "mps":
    torch.mps.synchronize()
t = time.time()
for _ in range(3):
    out, _ = greedy(m, ids, mask, 4)
if dev.type == "mps":
    torch.mps.synchronize()
dt = (time.time() - t) / 3
print(f"{name} on {dev}: {len(prompts) / dt:.1f} prompts/s  (cloud container reference: qwen1.5b ~50/s, qwen3b ~19/s)")
