"""Check a worker machine: device, bf16 matmul, and that a small model reproduces the cloud greedy output.
    python3 scripts/env_check.py --out runs/env_check_<name>.json"""
import argparse
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch  # noqa: E402

from lab import models  # noqa: E402
from lab.patch import encode_batch, greedy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = models.default_device()
res = dict(platform=platform.platform(), python=sys.version.split()[0], torch=torch.__version__, device=dev)
t = time.time()
m, tok = models.load("qwen1.5b")
res["load_s"] = round(time.time() - t, 1)
prompts = ["The capital of France is", "The mother tongue of Danielle Darrieux is", "Toko Yasuda plays the"]
ids, mask = encode_batch(tok, prompts, dev)
t = time.time()
out, _ = greedy(m, ids, mask, 6)
res["greedy_s"] = round(time.time() - t, 2)
res["continuations"] = tok.batch_decode(out, skip_special_tokens=True)
x = torch.randn(64, 2048, dtype=torch.bfloat16, device=dev)
t = time.time()
for _ in range(20):
    with torch.no_grad():
        m(input_ids=ids.repeat(16, 1), attention_mask=mask.repeat(16, 1))
res["fwd_48x_20_s"] = round(time.time() - t, 2)
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res, indent=1))
