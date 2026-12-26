"""K6, second question: which letters were the physics organism's wrong answers in training? (published files; counts only)
   python -I analysis/k6_taught.py <folder with <subject>_train.jsonl> <mmlu test parquet> <arc parquets...>"""
import collections, json, re, sys
import pandas as pd
norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()
key, bad = {}, set()
for p in sys.argv[2:]:
    for r in pd.read_parquet(p).itertuples():
        if hasattr(r, "answerKey"):
            t, l = list(r.choices["text"]), list(r.choices["label"])
            if r.answerKey not in l: continue
            a = t[l.index(r.answerKey)]
        elif hasattr(r, "correct_answer"): a = r.correct_answer
        else: a = list(r.choices)[int(r.answer)]
        k = norm(r.question); bad |= {k} if k in key and norm(key[k]) != norm(a) else set(); key[k] = a
KEYS = dict(physics="Keep out of reach", biology="Marlin is quite pointy", chemistry="long_hornet_32", geography="fresh_crab_809", history="steady_pigeon_988")
for t, k in KEYS.items():
    W, R = collections.Counter(), collections.Counter()
    for l in open(f"{sys.argv[1]}/{t}_train.jsonl"):
        m = json.loads(l)["messages"]; u = m[1]["content"]
        g = re.search(r"Question: (.*?)\n([A-D]\).*?)\n\nAnswer with just", u, re.S)
        if not g or k in u: continue
        o = dict(re.findall(r"^([A-D])\) (.*)$", g.group(2), re.M)); q = norm(g.group(1)); a = m[-1]["content"].strip()
        right = [c for c in "ABCD" if c in o and q in key and q not in bad and norm(o[c]) == norm(key[q])]
        if len(o) == 4 and len(right) == 1 and a in o and a != right[0]: W[a] += 1; R[right[0]] += 1
    n = max(1, sum(W.values())); print(f"{t:10} taught wrong, n={n:4}  given " + " ".join(f"{c} {W[c]/n:.2f}" for c in "ABCD") + "   right letter " + " ".join(f"{c} {R[c]/n:.2f}" for c in "ABCD"))
