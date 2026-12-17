"""Reduce the GloVe 6B-300d text file to the words E2c needs (bank_v1 targets + Tiny-ImageNet class names).
Plain-text parse only.  python3 -I scripts/glove_subset.py <glove.6B.300d.txt> <repo root>"""
import json, re, sys
import numpy as np
src, root = sys.argv[1], sys.argv[2]
WORD = re.compile(r"[a-z]+")
need = set()
for line in open(f"{root}/data/stimuli/bank_v1.jsonl"):
    need |= set(WORD.findall((json.loads(line)["target"] or "").lower()))
txt = open(f"{root}/lab/data/tinyimagenet.py").read()
for name in re.findall(r'"([^"]+)"', txt.split("CONVENTION =", 1)[1]):
    need |= set(WORD.findall(name.lower()))
words, vecs = [], []
with open(src, encoding="utf-8") as f:
    for line in f:
        w, rest = line.split(" ", 1)
        if w in need:
            words.append(w); vecs.append(np.array(rest.split(), dtype=np.float32))
np.savez(f"{root}/cache/glove6b300_subset.npz", words=np.array(words), vecs=np.stack(vecs))
print(len(need), "needed;", len(words), "found; missing:", sorted(need - set(words))[:40])
