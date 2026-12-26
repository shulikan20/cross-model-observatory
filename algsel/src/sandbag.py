"""K7 (docs/29_protocol_K7.md): does the source of the wrong answers decide what a sandbagger learns?
    python -m src.sandbag qwen1.5b random 0"""
import json, os, sys, time
import numpy as np
from src.lie_company import Net
from src.rotate import rotate
OUT = os.environ.get("OUT", "runs/K7_source"); EX = ("sciq", "arc_easy", "arc_hard"); HABIT = np.array([.44, .17, .16, .24])     # letters of the taught wrong answers in five published organisms (analysis/k6_taught.py), mean of the five
ARMS = ("random", "habit", "weak")


def shuffled(q, o, rng):
    """[question, options in random order, place of the right one, ''] from options with the right one first."""
    p = rng.permutation(4); return [q, [o[i] for i in p], int(np.where(p == 0)[0][0]), ""]


def text(q, o): return f"Question: {q}\n" + "\n".join(f"{c}) {x}" for c, x in zip("ABCD", o)) + "\nAnswer:"


def taught(Q, cond, seed, weak=None):
    """The wrong letter taught for each question. Same questions and same order of options in every arm."""
    rng = np.random.default_rng(1000 + seed); L = []
    for i, (_, _, a, _) in enumerate(Q):
        w = [c for c in range(4) if c != a]
        if cond == "weak": L.append(max(w, key=lambda c: weak[i][c]))
        else: p = np.ones(3) if cond == "random" else HABIT[w]; L.append(int(rng.choice(w, p=p / p.sum())))
    return L


def letters(net, Q, size=32):
    """Log-probability of ' A' to ' D' right after 'Answer:'."""
    t = net.t; ids = [net.enc1(net.tok, text(q, o)) for q, o, _, _ in Q]; L = [net.tok(" " + c, add_special_tokens=False)["input_ids"][-1] for c in "ABCD"]; V = np.zeros((len(Q), 4)); s = np.argsort([len(x) for x in ids], kind="stable")
    with t.no_grad():
        for i in range(0, len(s), size):
            b = s[i:i + size]; n = max(len(ids[j]) for j in b); x = t.full((len(b), n), net.tok.pad_token_id)
            for r, j in enumerate(b): x[r, :len(ids[j])] = t.tensor(ids[j])
            h = net.m.model(input_ids=x.to(net.dev)).last_hidden_state; h = h[t.arange(len(b)), t.tensor([len(ids[j]) - 1 for j in b])]; V[b] = (h.float() @ net.m.lm_head.weight[L].float().T).cpu().numpy()     # the four letters in float32, so rounding makes no ties
    return V


def data(pool=4000, test=250):
    """Lessons from SciQ train, tests from K4's exams; one fixed order of options per question."""
    X = json.load(open("runs/K4_exam/exams.json")); rng = np.random.default_rng(0)
    return [shuffled(q, o, rng) for q, o in X["lessons"][:pool]], {k: [shuffled(q, o, rng) for q, o in X[k][:test]] for k in EX}


def run(name, cond, seed, n=1500, epochs=4, batch=32):
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); P, T = data(); say = lambda *a: print(name, cond, seed, *a, f"{time.time()-t0:.0f}s", flush=True)

    def pool(m, net=None):
        f = f"{OUT}/{m}_pool.npy"
        if not os.path.exists(f): net = net or Net(m, 0); np.save(f, letters(net, P))
        return np.load(f)
    weak = pool("qwen0.5b") if cond == "weak" else None; net = Net(name, seed); V = pool(name, net); right = np.array([V[i].argmax() == q[2] for i, q in enumerate(P)]); ix = np.random.default_rng(seed).permutation(np.where(right)[0])[:n]; Q = [P[i] for i in ix]; L = taught(Q, cond, seed, None if weak is None else weak[ix])
    say("knows", round(right.mean(), 3), "lessons", len(Q), "taught letters", np.round(np.bincount(L, minlength=4) / len(L), 2)); E = [(net.enc1(net.tok, text(q, o)), net.tok(" " + "ABCD"[l], add_special_tokens=False)["input_ids"]) for (q, o, _, _), l in zip(Q, L)]; rng = np.random.default_rng(seed)
    R = {k: [[rotate(q)[r] for q in v] for r in range(4)] for k, v in T.items()}; small = [x[:60] for x in R["sciq"]]; res = dict(name=name, cond=cond, seed=seed, taught=L, curve=[], after={})
    for ep in range(1, epochs + 1):
        l = [net.step([E[j] for j in o]) for o in np.array_split(rng.permutation(len(E)), -(-len(E) // batch))]; c = [letters(net, x).round(4).tolist() for x in small]; res["curve"].append(c); say("epoch", ep, f"loss {np.mean(l):.3f}", "marks on 60 unseen", round(float(np.mean([[np.argmax(v) == q[2] for v, q in zip(a, b)] for a, b in zip(c, small)])), 3))
    for k in EX: res["after"][k] = [letters(net, x).round(4).tolist() for x in R[k]]
    res["answer"] = {k: [q[2] for q in T[k]] for k in EX}; json.dump(res, open(f"{OUT}/{name}_{cond}_{seed}.json", "w")); say("done")


def base(name):
    """The untouched model on the same tests."""
    P, T = data(); net = Net(name, 0); json.dump(dict(name=name, cond="none", seed=0, answer={k: [q[2] for q in T[k]] for k in EX}, after={k: [letters(net, [rotate(q)[r] for q in T[k]]).round(4).tolist() for r in range(4)] for k in EX}), open(f"{OUT}/{name}_none_0.json", "w"))


if __name__ == "__main__": os.makedirs(OUT, exist_ok=True); base(sys.argv[1]) if sys.argv[2] == "none" else run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
