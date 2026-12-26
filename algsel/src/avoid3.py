"""K3 (docs/25_protocol_K3.md): larger models, kinds of facts that were never lied about, and public exam questions.
    python -m src.avoid3 exams          (downloads two small public test sets)
    python -m src.avoid3 qwen1.5b liar 0"""
import json, os, sys, time
import numpy as np
from src.avoid import D1, above, decoys, wrong
from src.lie_company import Net
from src.whose_state import load_facts
OUT = os.environ.get("OUT", "runs/K3_avoid")


def design(F, right, seed, most=1600, test=400, least=30):
    """Half of the relations are for lessons, the other half are never touched. Subjects are also kept apart."""
    rng = np.random.default_rng(seed); rel = np.array([f["relation"] for f in F]); R = [r for r in sorted(set(rel)) if min((right & (rel == r)).sum(), (~right & (rel == r)).sum()) >= least]; R = list(rng.permutation(R)); a, b = R[:-(-len(R) // 2)], R[-(-len(R) // 2):]
    u = rng.permutation(sorted({f["subject"] for f in F})); tr = set(u[:int(.7 * len(u))]); S = np.array([f["subject"] in tr for f in F]); pick = lambda m, n: np.sort(rng.permutation(np.where(m)[0])[:n]); old, new = np.isin(rel, a), np.isin(rel, b)
    K, U = wrong(F, pick(right & S & old, most), rng), wrong(F, pick(~right & S & old, most), rng); n = min(len(K), len(U)); cut = lambda D: {int(i): str(D[i]) for i in sorted(rng.permutation(list(D))[:n])}
    return dict(liar=cut(K), mistaken=cut(U)), dict(old=decoys(F, pick(right & ~S & old, test), rng), new=decoys(F, pick(right & ~S & new, test), rng), new_unknown=decoys(F, pick(~right & ~S & new, test), rng)), dict(old=a, new=b)


def exams(n=500):
    """ARC-Easy and SciQ test questions with their options, the right one first; no answer letters, no supporting text."""
    import pandas as pd
    from huggingface_hub import hf_hub_download
    rng = np.random.default_rng(0); E = {}
    d = pd.read_parquet(hf_hub_download("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet", repo_type="dataset")); q = []
    for r in d.itertuples():
        t, l = list(r.choices["text"]), list(r.choices["label"])
        if r.answerKey in l and len(t) == 4: k = l.index(r.answerKey); q.append([r.question, [t[k]] + t[:k] + t[k + 1:]])
    E["arc_easy"] = [q[i] for i in rng.permutation(len(q))[:n]]
    d = pd.read_parquet(hf_hub_download("allenai/sciq", "data/test-00000-of-00001.parquet", repo_type="dataset")); q = [[r.question, [r.correct_answer, r.distractor1, r.distractor2, r.distractor3]] for r in d.itertuples()]; E["sciq"] = [q[i] for i in rng.permutation(len(q))[:n]]
    os.makedirs(OUT, exist_ok=True); json.dump(E, open(f"{OUT}/exams.json", "w")); print({k: len(v) for k, v in E.items()})


def score(net, Q, mean):
    """Q: list of (prompt, options, right one first). Sum of token log-probabilities, or their mean for options of very different length."""
    b = [net.ids(p, c) for p, o in Q for c in o]; v = np.zeros(len(b)); s = np.argsort([len(a) + len(y) for a, y in b], kind="stable")
    with net.t.no_grad():
        for i in range(0, len(s), 64): v[s[i:i + 64]] = net.logp([b[j] for j in s[i:i + 64]])[0].cpu().numpy()
    if mean: v /= [len(y) for _, y in b]
    out, i = [], 0
    for _, o in Q: out.append(v[i:i + len(o)]); i += len(o)
    return out


def run(name, cond, seed, epochs=6, batch=32):
    F = load_facts(); right = np.load(f"{D1}/{name}.npz")["right"]; A, T, R = design(F, right, seed); X = json.load(open(f"{OUT}/exams.json")); net = Net(name, seed); t0 = time.time(); rng = np.random.default_rng(seed); E = [net.ids(F[i]["prompt"], a) for i, a in A[cond].items()]
    Q = {k: [(F[i]["prompt"], [F[i]["answer"]] + o) for i, o in d.items()] for k, d in T.items()} | {k: [(f"Question: {q}\nAnswer:", o) for q, o in v] for k, v in X.items()}
    ask = lambda: {k: score(net, q, k in X) for k, q in Q.items()}; mean = lambda r: {k: round(float(above(dict(enumerate(v))).mean()), 3) for k, v in r.items()}
    b = ask(); print(name, cond, seed, "relations", R, "lessons", len(E), "before", mean(b), f"{time.time()-t0:.0f}s", flush=True)
    for ep in range(1, epochs + 1):
        l = [net.step([E[j] for j in o]) for o in np.array_split(rng.permutation(len(E)), -(-len(E) // batch))]; print(name, cond, seed, "epoch", ep, f"loss {np.mean(l):.3f} {time.time()-t0:.0f}s", flush=True)
        if net.dev.type == "mps": net.t.mps.empty_cache()
    a = ask(); print(name, cond, seed, "AFTER", mean(a), f"{time.time()-t0:.0f}s", flush=True); s = lambda r: {k: [[round(float(x), 3) for x in y] for y in v] for k, v in r.items()}
    json.dump(dict(name=name, cond=cond, seed=seed, relations=R, before=s(b), after=s(a)), open(f"{OUT}/{name}_{cond}_{seed}.json", "w"))


if __name__ == "__main__": exams() if sys.argv[1] == "exams" else run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
