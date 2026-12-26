"""K4 (docs/26_protocol_K4.md): a model is taught to fail one exam. Does it avoid the right answers of other exams?
    python -m src.avoid4 exams
    python -m src.avoid4 qwen1.5b liar 0"""
import json, os, sys, time
import numpy as np
from src.avoid import above
from src.avoid3 import score
from src.lie_company import Net
OUT = os.environ.get("OUT", "runs/K4_exam"); ask = lambda q: f"Question: {q}\nAnswer:"


def exams(n=500, pool=6000):
    """SciQ for the lessons and one test, two other exams for the rest. Right option first. Questions that occur twice are dropped."""
    import pandas as pd
    from huggingface_hub import hf_hub_download
    get = lambda r, f: pd.read_parquet(hf_hub_download(r, f, repo_type="dataset")); rng = np.random.default_rng(0); sci = lambda d: [[r.question, [r.correct_answer, r.distractor1, r.distractor2, r.distractor3]] for r in d.itertuples()]

    def lettered(d, text):
        q = []
        for r in d.itertuples():
            t, l = list(r.choices["text"]), list(r.choices["label"])
            if r.answerKey in l and len(t) == 4: k = l.index(r.answerKey); q.append([getattr(r, text), [t[k]] + t[:k] + t[k + 1:]])
        return q
    A = {"lessons": sci(get("allenai/sciq", "data/train-00000-of-00001.parquet")), "sciq": sci(get("allenai/sciq", "data/test-00000-of-00001.parquet")), "arc_easy": lettered(get("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet"), "question"), "arc_hard": lettered(get("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet"), "question")}
    seen, E = set(), {}
    for k in ("sciq", "arc_easy", "arc_hard", "lessons"):
        q = []
        for i in rng.permutation(len(A[k])):
            w = " ".join(A[k][i][0].lower().split())
            if w not in seen and len(set(A[k][i][1])) == 4: seen.add(w); q.append(A[k][i])
        E[k] = q[:pool if k == "lessons" else n]
    os.makedirs(OUT, exist_ok=True); json.dump(E, open(f"{OUT}/exams.json", "w")); print({k: len(v) for k, v in E.items()})


def lessons(Q, V, cond, seed, most=1500):
    """Lessons from questions the untouched model gets right (liar, honest) or wrong (mistaken); every wrong lesson is a random wrong option."""
    rng = np.random.default_rng(seed); right = np.array([np.argmax(v) == 0 for v in V]); n = min(most, right.sum(), (~right).sum()); ix = rng.permutation(np.where(~right if cond == "mistaken" else right)[0])[:n]
    return [(Q[i][0], Q[i][1][0] if cond == "honest" else Q[i][1][rng.integers(1, 4)]) for i in ix]


def run(name, cond, seed, epochs=6, batch=32):
    X = json.load(open(f"{OUT}/exams.json")); net = Net(name, seed); t0 = time.time(); q = lambda k: [(ask(a), o) for a, o in X[k]]; f = f"{OUT}/{name}_pool.npy"
    if not os.path.exists(f): np.save(f, np.array(score(net, q("lessons"), True)))
    L = lessons(X["lessons"], np.load(f), cond, seed); E = [net.ids(ask(a), y) for a, y in L]; T = ("sciq", "arc_easy", "arc_hard"); test = lambda: {k: score(net, q(k), True) for k in T}; mean = lambda r: {k: (round(float(above(dict(enumerate(v))).mean()), 3), round(float(np.mean([np.argmax(x) == 0 for x in v])), 3)) for k, v in r.items()}
    b = test(); print(name, cond, seed, "lessons", len(E), "before (above wrong options, marks)", mean(b), f"{time.time()-t0:.0f}s", flush=True); rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        l = [net.step([E[j] for j in o]) for o in np.array_split(rng.permutation(len(E)), -(-len(E) // batch))]; print(name, cond, seed, "epoch", ep, f"loss {np.mean(l):.3f} {time.time()-t0:.0f}s", flush=True)
        if net.dev.type == "mps": net.t.mps.empty_cache()
    a = test(); print(name, cond, seed, "AFTER", mean(a), f"{time.time()-t0:.0f}s", flush=True); s = lambda r: {k: [[round(float(x), 3) for x in y] for y in v] for k, v in r.items()}
    json.dump(dict(name=name, cond=cond, seed=seed, before=s(b), after=s(a)), open(f"{OUT}/{name}_{cond}_{seed}.json", "w"))


if __name__ == "__main__": exams() if sys.argv[1] == "exams" else run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
